# -*- coding: utf-8 -*-
"""评估 MDGNet-P4：SWA 权重平均 + 校准 DDI 解码（Cal）+ 逐药阈值校准 + 三种子集成。

与 eval_mdgnet_cal.py 同口径，但模型为 models_p4.MDGNetP4（按 variant 开关构建），
checkpoint 目录为 saved/MDGNet_P4/{variant}_s{seed}（train_mdgnet_p4.py 产出，
含 history.pkl 与 Epoch_*_TARGET_*_JA_*_DDI_*.model）。

输出（默认 outputs/mdgnet_runs/mdgnet_p4_cal/）：
  {variant}_swa_s{seed}_{split}.pkl / {variant}_best_s{seed}_{split}.pkl   缓存的逐就诊 logits
  mdgnet_{variant}_cal_results.json                                       全部指标

用法（在 src 目录下）：
  python -B eval_mdgnet_p4_cal.py --variant p4 --seed 727 --auto_swa --eval_best
  python -B eval_mdgnet_p4_cal.py --variant p4 --seed all --auto_swa --eval_best
"""
import os
import sys
import glob
import json
import pickle
import argparse

import numpy as np
import dill
import torch

sys.stdout.reconfigure(encoding='utf-8')
SRC = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC)
sys.path.insert(0, SRC)

from exp_emb_dim import load_data
from extract_logits import DEVICE
import exp_decode_ddi as E
from exp_ensemble_decode import visit_metrics, patient_agg
from models_p4 import MDGNetP4
from train_mdgnet_p4 import VARIANTS

ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'
DEFAULT_BASE = os.path.join(SRC, '..', 'saved', 'MDGNet_P4')
DEFAULT_OUT = os.path.join(ROOT, 'outputs', 'mdgnet_runs', 'mdgnet_p4_cal')
SEEDS = [727, 2023, 3407]


def build_p4(bundle, variant):
    cfg = VARIANTS[variant]
    return MDGNetP4(
        bundle['voc_size'], bundle['ehr_adj'], bundle['ddi_adj'], bundle['ddi_mask_H'],
        bundle['MPNNSet'], bundle['N_fingerprint'], bundle['average_projection'],
        emb_dim=512, device=DEVICE,
        use_llm=False, use_transformer=False,
        use_mpnn=True, use_med_history=True,
        use_mol_agg=False, use_ddi_personal=False,
        use_set_gen=True,
        use_attn_pool=cfg['use_attn_pool'],
        use_interact_head=cfg['use_interact_head'],
        use_set_enc=cfg['use_set_enc'],
    )


def seed_dir(base_dir, variant, seed):
    p = os.path.join(base_dir, f'{variant}_s{seed}')
    if not os.path.isdir(p):
        raise FileNotFoundError(f'variant {variant} seed {seed}: no saved dir {p}')
    return p


def auto_swa_epochs(d, min_epoch=20, topk=3):
    h = dill.load(open(os.path.join(d, 'history.pkl'), 'rb'))
    ja = np.array(h['ja'], dtype=float)
    saved = []
    for f in glob.glob(os.path.join(d, 'Epoch_*.model')):
        ep = int(os.path.basename(f).split('_')[1])
        if ep < len(ja):
            saved.append(ep)
    saved = sorted(set(saved), key=lambda e: ja[e], reverse=True)
    picked = [e for e in saved if e >= min_epoch][:topk]
    if not picked:
        picked = saved[:topk]
    return sorted(picked)


def ckpt_path_for_epoch(d, epoch):
    matches = sorted(glob.glob(os.path.join(d, f'Epoch_{epoch}_*.model')))
    if not matches:
        raise FileNotFoundError(f'no Epoch_{epoch} checkpoint under {d}')
    return matches[0]


def load_swa_state(d, epochs):
    states, files = [], []
    for e in epochs:
        p = ckpt_path_for_epoch(d, e)
        states.append(torch.load(p, map_location='cpu'))
        files.append(os.path.basename(p))
    avg = {}
    for k in states[0].keys():
        avg[k] = sum(sd[k].float() for sd in states) / len(states)
    return avg, files


def extract_logits(model, data, tag=''):
    logits_list, gts, lens = [], [], []
    with torch.no_grad():
        for step, patient in enumerate(data):
            lens.append(len(patient))
            for adm_idx, adm in enumerate(patient):
                out, _ = model(patient[:adm_idx + 1])
                logits_list.append(out.squeeze(0).detach().cpu().numpy().astype(np.float32))
                gts.append(list(map(int, adm[2])))
            if step % 300 == 0:
                print(f'    forward {tag} {step}/{len(data)}', flush=True)
    return np.stack(logits_list), gts, lens


def _probs(logits, lam):
    t = torch.tensor(logits, dtype=torch.float32)
    if lam and lam > 0:
        t = E.apply_penalty(t, lam, 1)
    return torch.sigmoid(t).numpy()


def evaluate(logits, gt, lens, tau=0.5, lam=0.0):
    prob = _probs(logits, lam)
    pred = (prob >= tau).astype(np.float32)
    y_gt = np.zeros((len(gt), logits.shape[1]), dtype=np.float32)
    for i, g in enumerate(gt):
        y_gt[i, g] = 1
    vm = visit_metrics(pred, prob, y_gt)
    metrics, _ = patient_agg(vm, lens)
    return metrics


def tune_perdrug_thresholds(logits, gt, lens, lam, lo=0.15, hi=0.85, step=0.025):
    """每个药物在验证集上按 F1 选阈值。"""
    prob = _probs(logits, lam)
    y_gt = np.zeros((len(gt), logits.shape[1]), dtype=np.float32)
    for i, g in enumerate(gt):
        y_gt[i, g] = 1
    ths = np.full(logits.shape[1], 0.5, dtype=np.float32)
    grid = np.arange(lo, hi + 1e-9, step)
    for j in range(logits.shape[1]):
        best = (-1.0, 0.5)
        for th in grid:
            pr = prob[:, j] >= th
            tp = float((pr * y_gt[:, j]).sum())
            f1 = 2 * tp / max(1e-9, pr.sum() + y_gt[:, j].sum())
            if f1 > best[0]:
                best = (f1, float(th))
        ths[j] = best[1]
    return ths


def evaluate_perdrug(logits, gt, lens, ths, lam):
    prob = _probs(logits, lam)
    pred = (prob >= ths[None, :]).astype(np.float32)
    y_gt = np.zeros((len(gt), logits.shape[1]), dtype=np.float32)
    for i, g in enumerate(gt):
        y_gt[i, g] = 1
    vm = visit_metrics(pred, prob, y_gt)
    metrics, _ = patient_agg(vm, lens)
    return metrics


def fmt(m):
    return (f"JA={m['jaccard']:.4f} F1={m['avg_f1']:.4f} PRAUC={m['prauc']:.4f} "
            f"DDI={m['ddi_rate']:.5f} Med={m['avg_med']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', type=str, default='p4', choices=list(VARIANTS.keys()))
    ap.add_argument('--seed', type=str, required=True, choices=['727', '2023', '3407', 'all'])
    ap.add_argument('--splits', nargs='+', default=['eval', 'test'])
    ap.add_argument('--tau', type=float, default=0.50)
    ap.add_argument('--lam', type=float, default=0.10)
    ap.add_argument('--ddi_cap', type=float, default=0.06,
                    help='逐药阈值校准时在验证集上选择满足 DDI<=cap 的最大 Jaccard 的 λ')
    ap.add_argument('--lam_grid', nargs='+', type=float, default=[0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50])
    ap.add_argument('--base_dir', type=str, default=DEFAULT_BASE)
    ap.add_argument('--auto_swa', action='store_true')
    ap.add_argument('--eval_best', action='store_true')
    ap.add_argument('--out_dir', type=str, default=DEFAULT_OUT)
    args = ap.parse_args()

    seeds = SEEDS if args.seed == 'all' else [int(args.seed)]
    base_dir = os.path.abspath(args.base_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    bundle = load_data()
    cache = {}
    swa_used = {}
    results = {}
    per_seed = {sp: [] for sp in args.splits}
    best_per_seed = {sp: [] for sp in args.splits}
    pd_per_seed = {sp: [] for sp in args.splits}

    def get_logits(seed, split, kind='swa'):
        key = (seed, split, kind)
        if key in cache:
            return cache[key]
        path = os.path.join(args.out_dir, f'{args.variant}_{kind}_s{seed}_{split}.pkl')
        if os.path.exists(path):
            d = pickle.load(open(path, 'rb'))
            cache[key] = (d['logits'], d['gt'], d['patient_lens'])
            return cache[key]
        d = seed_dir(base_dir, args.variant, seed)
        if kind == 'swa':
            if args.auto_swa:
                epochs = auto_swa_epochs(d)
            else:
                epochs = auto_swa_epochs(d, min_epoch=0)
            swa_used[seed] = epochs
            state, files = load_swa_state(d, epochs)
            print(f'[seed {seed}] SWA checkpoints: {files}', flush=True)
        else:
            h = dill.load(open(os.path.join(d, 'history.pkl'), 'rb'))
            best_ep = int(np.argmax(np.array(h['ja'], dtype=float)))
            p = ckpt_path_for_epoch(d, best_ep)
            state = torch.load(p, map_location='cpu')
            files = [os.path.basename(p)]
            print(f'[seed {seed}] best checkpoint: {files[0]}', flush=True)
        model = build_p4(bundle, args.variant)
        model.load_state_dict(state)
        model.to(DEVICE)
        model.eval()
        logits, gt, lens = extract_logits(model, bundle[f'data_{split}'], tag=f's{seed}')
        with open(path, 'wb') as f:
            pickle.dump({'logits': logits, 'gt': gt, 'patient_lens': lens,
                         'seed': seed, 'split': split, 'kind': kind, 'ckpt_files': files}, f)
        cache[key] = (logits, gt, lens)
        return cache[key]

    for s in seeds:
        results[str(s)] = {}
        for sp in args.splits:
            logits, gt, lens = get_logits(s, sp, 'swa')
            m0 = evaluate(logits, gt, lens, args.tau, 0.0)
            m1 = evaluate(logits, gt, lens, args.tau, args.lam)
            results[str(s)][sp] = {'swa_tau050_lam0': m0, 'swa_cal': m1}
            per_seed[sp].append(m1)
            print(f'[seed {s} {sp}] SWA(lam=0): {fmt(m0)}', flush=True)
            print(f'[seed {s} {sp}] MDGNet-P4-Cal(lam={args.lam:.2f}, tau={args.tau:.2f}): {fmt(m1)}', flush=True)
            if args.eval_best:
                lb, gb, lenb = get_logits(s, sp, 'best')
                mb = evaluate(lb, gb, lenb, args.tau, 0.0)
                results[str(s)][sp]['best_tau050_lam0'] = mb
                best_per_seed[sp].append(mb)
                print(f'[seed {s} {sp}] best-ckpt baseline(tau=0.50): {fmt(mb)}', flush=True)

    # ---- 逐药阈值校准：λ 与阈值均在验证集上选（DDI<=cap 下最大 JA），测试集只报告 ----
    if 'eval' in args.splits and 'test' in args.splits:
        sel = {}
        for s in seeds:
            le, ge, lne = get_logits(s, 'eval', 'swa')
            best_cfg = None
            for lam in args.lam_grid:
                ths = tune_perdrug_thresholds(le, ge, lne, lam)
                me = evaluate_perdrug(le, ge, lne, ths, lam)
                print(f'[seed {s} eval] perdrug lam={lam:.2f}: JA={me["jaccard"]:.4f} '
                      f'DDI={me["ddi_rate"]:.4f} Med={me["avg_med"]:.1f}', flush=True)
                if me['ddi_rate'] <= args.ddi_cap and (best_cfg is None or me['jaccard'] > best_cfg[2]['jaccard']):
                    best_cfg = (lam, ths, me)
            if best_cfg is None:
                # 没有任何 λ 满足 DDI 约束：取 DDI 最小者
                lam = max(args.lam_grid)
                ths = tune_perdrug_thresholds(le, ge, lne, lam)
                me = evaluate_perdrug(le, ge, lne, ths, lam)
                best_cfg = (lam, ths, me)
            lam, ths, me = best_cfg
            lt, gt_, lnt = get_logits(s, 'test', 'swa')
            mt = evaluate_perdrug(lt, gt_, lnt, ths, lam)
            results[str(s)]['test_perdrug_cal'] = {'lam': lam, 'eval': me, 'test': mt}
            pd_per_seed['test'].append(mt)
            sel[str(s)] = lam
            print(f'[seed {s}] per-drug cal (lam={lam:.2f}) | eval: {fmt(me)} | test: {fmt(mt)}', flush=True)
        results['perdrug_selected_lam'] = sel

    if len(seeds) == 3:
        results['ensemble'] = {}
        for sp in args.splits:
            lg = [get_logits(s, sp, 'swa')[0] for s in SEEDS]
            gt, lens = get_logits(SEEDS[0], sp, 'swa')[1], get_logits(SEEDS[0], sp, 'swa')[2]
            ens = np.mean(np.stack(lg, 0), axis=0)
            m0 = evaluate(ens, gt, lens, args.tau, 0.0)
            m1 = evaluate(ens, gt, lens, args.tau, args.lam)
            results['ensemble'][sp] = {'ens_tau050_lam0': m0, 'ens_cal': m1}
            print(f'[ensemble {sp}] SWA-logit-avg(lam=0): {fmt(m0)}', flush=True)
            print(f'[ensemble {sp}] MDGNet-P4-Cal ensemble(lam={args.lam:.2f}, tau={args.tau:.2f}): {fmt(m1)}', flush=True)
        if 'eval' in args.splits and 'test' in args.splits:
            le, ge, lne = [get_logits(s, 'eval', 'swa') for s in SEEDS][0]
            ens_e = np.mean(np.stack([get_logits(s, 'eval', 'swa')[0] for s in SEEDS], 0), axis=0)
            ens_t = np.mean(np.stack([get_logits(s, 'test', 'swa')[0] for s in SEEDS], 0), axis=0)
            best_cfg = None
            for lam in args.lam_grid:
                ths = tune_perdrug_thresholds(ens_e, ge, lne, lam)
                me = evaluate_perdrug(ens_e, ge, lne, ths, lam)
                if me['ddi_rate'] <= args.ddi_cap and (best_cfg is None or me['jaccard'] > best_cfg[2]['jaccard']):
                    best_cfg = (lam, ths, me)
            if best_cfg is not None:
                lam, ths, me = best_cfg
                gt, lnt = get_logits(SEEDS[0], 'test', 'swa')[1], get_logits(SEEDS[0], 'test', 'swa')[2]
                mt = evaluate_perdrug(ens_t, gt, lnt, ths, lam)
                results['ensemble']['test_perdrug_cal'] = {'lam': lam, 'eval': me, 'test': mt}
                print(f'[ensemble] per-drug cal (lam={lam:.2f}) | eval: {fmt(me)} | test: {fmt(mt)}', flush=True)

    summary = {}
    for sp in args.splits:
        if len(per_seed[sp]) == 3:
            summary[sp] = {}
            for k in ['jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med']:
                vals = [m[k] for m in per_seed[sp]]
                summary[sp][k] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=1))}
            s = summary[sp]
            print(f"[SUMMARY {sp}] single-seed P4-Cal: JA={s['jaccard']['mean']:.4f}±{s['jaccard']['std']:.4f} "
                  f"F1={s['avg_f1']['mean']:.4f}±{s['avg_f1']['std']:.4f} "
                  f"PRAUC={s['prauc']['mean']:.4f}±{s['prauc']['std']:.4f} "
                  f"DDI={s['ddi_rate']['mean']:.5f}±{s['ddi_rate']['std']:.5f} "
                  f"Med={s['avg_med']['mean']:.2f}±{s['avg_med']['std']:.2f}", flush=True)
        if args.eval_best and len(best_per_seed[sp]) == 3:
            bs = {}
            for k in ['jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med']:
                vals = [m[k] for m in best_per_seed[sp]]
                bs[k] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=1))}
            summary[sp + '_best'] = bs
            print(f"[SUMMARY {sp}] best-ckpt: JA={bs['jaccard']['mean']:.4f}±{bs['jaccard']['std']:.4f}", flush=True)

    out = {'variant': args.variant, 'seeds': seeds, 'tau': args.tau, 'lam': args.lam,
           'auto_swa': bool(args.auto_swa), 'swa_epochs_used': {str(k): v for k, v in swa_used.items()},
           'results': results, 'summary': summary}
    out_path = os.path.join(args.out_dir, f'mdgnet_{args.variant}_cal_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('saved:', out_path, flush=True)


if __name__ == '__main__':
    main()
