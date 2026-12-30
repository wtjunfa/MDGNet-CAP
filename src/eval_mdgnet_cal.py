# -*- coding: utf-8 -*-
"""独立复现 MDGNet-Cal（SWA 权重平均 + 校准 DDI 解码）推理结果。

不依赖任何预缓存 logits，直接从原始训练 checkpoint 出发：
  1. 读取某 seed 的若干后期 checkpoint（旧权重：s727=ep21/24/28, s2023=ep25/30/35, s3407=ep28/29/44；
     重训权重加 --auto_swa 时：按验证集 Jaccard 在后期（epoch>=20）已保存 checkpoint 中选最高的 3 个）；
  2. 等权平均 state_dict 得到 SWA 模型；
  3. 在 data_eval / data_test 上逐就诊前向得到 logits；
  4. 计算：
       - SWA 单模型（τ=0.50, λ=0）
       - MDGNet-Cal 单种子（τ=0.50, λ=0.10 校准 DDI 解码）
  5. --seed all 时额外计算三种子 logit 集成（τ=0.50, λ=0 / λ=0.10）并输出 3 种子均值 ± 标准差。
  6. 加 --eval_best 时额外评估各 seed 验证集最优 checkpoint（基线对照）。

用法（在 src 目录下）：
  # 旧权重（Desktop 目录，固定 epoch）
  python -B eval_mdgnet_cal.py --seed 727
  python -B eval_mdgnet_cal.py --seed all

  # 本次重训的新权重（MDGNet_release/src/saved），自动选 SWA checkpoint
  python -B eval_mdgnet_cal.py --seed all --base_dir saved --auto_swa --eval_best \
      --out_dir ../../outputs/mdgnet_runs/mdgnet_cal_retrain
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
from extract_logits import build_base, DEVICE
import exp_decode_ddi as E
from exp_ensemble_decode import visit_metrics, patient_agg

BASE_DIR = r'C:/Users/JUNFA/Desktop/LLMDGTN_重新跑数据/llmdgtn/saved'
ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'
DEFAULT_OUT = os.path.join(ROOT, 'outputs', 'mdgnet_runs', 'mdgnet_cal_selfcheck')
SEEDS = [727, 2023, 3407]
SWA_EPOCHS = {
    727: [21, 24, 28],
    2023: [25, 30, 35],
    3407: [28, 29, 44],
}


def seed_dir(base_dir, seed):
    for name in (f'MDGNet_512_sg_full_s{seed}', f'LLMDGTN_512_sg_full_s{seed}'):
        p = os.path.join(base_dir, name)
        if os.path.isdir(p):
            return p
    raise FileNotFoundError(f'seed {seed}: no saved dir under {base_dir}')


def ckpt_path_for_epoch(d, epoch):
    matches = sorted(glob.glob(os.path.join(d, f'Epoch_{epoch}_*.model')))
    if not matches:
        raise FileNotFoundError(f'no Epoch_{epoch} checkpoint under {d}')
    return matches[0]


def auto_swa_epochs(d, min_epoch=20, topk=3):
    h = dill.load(open(os.path.join(d, 'history.pkl'), 'rb'))
    ja = np.array(h['ja'][:50], dtype=float)
    saved_epochs = []
    for f in glob.glob(os.path.join(d, 'Epoch_*.model')):
        ep = int(os.path.basename(f).split('_')[1])
        if ep >= min_epoch:
            saved_epochs.append(ep)
    saved_epochs = sorted(set(saved_epochs), key=lambda e: ja[e], reverse=True)
    return sorted(saved_epochs[:topk])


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


def evaluate(logits_np, gt, lens, tau, lam):
    logits = torch.tensor(logits_np, dtype=torch.float32)
    if lam and lam > 0:
        logits = E.apply_penalty(logits, lam, 1)
    prob = torch.sigmoid(logits).numpy()
    pred = (prob >= tau).astype(np.float32)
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
    ap.add_argument('--seed', type=str, required=True, choices=['727', '2023', '3407', 'all'])
    ap.add_argument('--splits', nargs='+', default=['eval', 'test'])
    ap.add_argument('--tau', type=float, default=0.50)
    ap.add_argument('--lam', type=float, default=0.10)
    ap.add_argument('--base_dir', type=str, default=BASE_DIR,
                    help='含 MDGNet_512_sg_full_s{seed} 或 LLMDGTN_512_sg_full_s{seed} 的根目录')
    ap.add_argument('--auto_swa', action='store_true',
                    help='按验证集 Jaccard 从后期(epoch>=20)已保存 checkpoint 中自动选 top-3 作为 SWA 集合')
    ap.add_argument('--eval_best', action='store_true', help='同时评估各 seed 验证集最优 checkpoint（基线）')
    ap.add_argument('--out_dir', type=str, default=DEFAULT_OUT)
    args = ap.parse_args()

    seeds = SEEDS if args.seed == 'all' else [int(args.seed)]
    base_dir = os.path.abspath(args.base_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    bundle = load_data()

    cache = {}
    swa_used = {}
    best_metrics = {}

    def get_logits(seed, split, kind='swa'):
        key = (seed, split, kind)
        if key in cache:
            return cache[key]
        path = os.path.join(args.out_dir, f'{kind}_s{seed}_{split}.pkl')
        if os.path.exists(path):
            d = pickle.load(open(path, 'rb'))
            cache[key] = (d['logits'], d['gt'], d['patient_lens'])
            return cache[key]
        d = seed_dir(base_dir, seed)
        if kind == 'swa':
            epochs = auto_swa_epochs(d) if args.auto_swa else SWA_EPOCHS[seed]
            swa_used[seed] = epochs
            state, files = load_swa_state(d, epochs)
            print(f'[seed {seed}] SWA checkpoints: {files}', flush=True)
        else:  # best
            h = dill.load(open(os.path.join(d, 'history.pkl'), 'rb'))
            best_ep = int(np.argmax(np.array(h['ja'][:50], dtype=float)))
            p = ckpt_path_for_epoch(d, best_ep)
            state = torch.load(p, map_location='cpu')
            files = [os.path.basename(p)]
            print(f'[seed {seed}] best checkpoint: {files[0]} (epoch index {best_ep})', flush=True)
        model = build_base(bundle)
        model.load_state_dict(state)
        model.to(DEVICE)
        model.eval()
        logits, gt, lens = extract_logits(model, bundle[f'data_{split}'], tag=f's{seed}')
        with open(path, 'wb') as f:
            pickle.dump({'logits': logits, 'gt': gt, 'patient_lens': lens,
                         'seed': seed, 'split': split, 'kind': kind, 'ckpt_files': files}, f)
        cache[key] = (logits, gt, lens)
        return cache[key]

    results = {}
    per_seed = {sp: [] for sp in args.splits}
    best_per_seed = {sp: [] for sp in args.splits}

    for s in seeds:
        results[str(s)] = {}
        for sp in args.splits:
            logits, gt, lens = get_logits(s, sp, 'swa')
            m0 = evaluate(logits, gt, lens, args.tau, 0.0)
            m1 = evaluate(logits, gt, lens, args.tau, args.lam)
            results[str(s)][sp] = {'swa_tau050_lam0': m0, 'swa_cal': m1}
            per_seed[sp].append(m1)
            print(f'[seed {s} {sp}] SWA(lam=0): {fmt(m0)}', flush=True)
            print(f'[seed {s} {sp}] MDGNet-Cal(lam={args.lam:.2f}, tau={args.tau:.2f}): {fmt(m1)}', flush=True)
            if args.eval_best:
                lb, gb, lenb = get_logits(s, sp, 'best')
                mb = evaluate(lb, gb, lenb, args.tau, 0.0)
                results[str(s)][sp]['best_tau050_lam0'] = mb
                best_per_seed[sp].append(mb)
                print(f'[seed {s} {sp}] best-ckpt baseline(tau=0.50): {fmt(mb)}', flush=True)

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
            print(f'[ensemble {sp}] MDGNet-Cal ensemble(lam={args.lam:.2f}, tau={args.tau:.2f}): {fmt(m1)}', flush=True)

    summary = {}
    for sp in args.splits:
        arrs = per_seed[sp]
        if len(arrs) == 3:
            summary[sp] = {}
            for k in ['jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med']:
                vals = [m[k] for m in arrs]
                summary[sp][k] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=1))}
            s = summary[sp]
            print(f'[SUMMARY {sp}] single-seed MDGNet-Cal: '
                  f"JA={s['jaccard']['mean']:.4f}±{s['jaccard']['std']:.4f} "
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
            print(f'[SUMMARY {sp}] best-ckpt baseline: '
                  f"JA={bs['jaccard']['mean']:.4f}±{bs['jaccard']['std']:.4f} "
                  f"F1={bs['avg_f1']['mean']:.4f}±{bs['avg_f1']['std']:.4f} "
                  f"PRAUC={bs['prauc']['mean']:.4f}±{bs['prauc']['std']:.4f} "
                  f"DDI={bs['ddi_rate']['mean']:.5f}±{bs['ddi_rate']['std']:.5f} "
                  f"Med={bs['avg_med']['mean']:.2f}±{bs['avg_med']['std']:.2f}", flush=True)

    out = {'seeds': seeds, 'tau': args.tau, 'lam': args.lam, 'base_dir': base_dir,
           'auto_swa': bool(args.auto_swa), 'swa_epochs_used': {str(k): v for k, v in swa_used.items()},
           'results': results, 'summary': summary}
    out_path = os.path.join(args.out_dir, 'mdgnet_cal_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('saved:', out_path, flush=True)


if __name__ == '__main__':
    main()
