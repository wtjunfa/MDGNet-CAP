# -*- coding: utf-8 -*-
"""Stage 0 (no retraining): inference-time improvements on existing clean-protocol models.

Experiments:
  1) temperature scaling (single-seed and 3-seed ensemble) selected on clean val
  2) greedy model soup over saved early checkpoints (clean val)
  3) multi-checkpoint logit ensemble (top-k saved epochs per seed) vs SWA
  4) greedy conflict-free DDI decoding on ensemble logits
Results -> outputs/mdgnet_runs/improve_plan/stage0_results.json
"""
import os, sys, json, pickle, glob, re, time
import numpy as np
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC)
sys.path.insert(0, SRC)

from clean_protocol import save_split, clean_patients
from exp_emb_dim import load_data
from eval_mdgnet_p4_cal import build_p4, ckpt_path_for_epoch, evaluate
from exp_ensemble_decode import visit_metrics, patient_agg
from exp_decode_ddi import greedy_conflict_free, DDI_ADJ
from stage0_utils import quiet_extract  # local helper

ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'
CP = os.path.join(ROOT, 'outputs', 'mdgnet_runs', 'clean_protocol')
OUT = os.path.join(ROOT, 'outputs', 'mdgnet_runs', 'improve_plan')
os.makedirs(OUT, exist_ok=True)
SEEDS = [727, 2023, 3407]
LAMS = [round(0.025 * i, 3) for i in range(17)]
DEV = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def metrics_from_pred(pred, prob, gt, lens):
    y = np.zeros((len(gt), prob.shape[1]), dtype=np.float32)
    for i, g in enumerate(gt):
        y[i, g] = 1
    vm = visit_metrics(pred.astype(np.float32), prob, y)
    m, _ = patient_agg(vm, lens)
    return {k: float(v) for k, v in m.items()}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def main():
    res = {}
    bundle = load_data()
    val_mask, test_mask = save_split(bundle)
    val_pats = clean_patients(bundle['data_test'], val_mask)
    test_pats = clean_patients(bundle['data_eval'], test_mask)

    # ---------- load cached SWA logits ----------
    pkls = {s: pickle.load(open(os.path.join(CP, f'swa_attn_s{s}.pkl'), 'rb')) for s in SEEDS}
    ens_val = np.mean(np.stack([pkls[s]['logits_val'] for s in SEEDS], 0), axis=0)
    ens_test = np.mean(np.stack([pkls[s]['logits_test'] for s in SEEDS], 0), axis=0)
    gt_v, lens_v = pkls[727]['gt_val'], pkls[727]['lens_val']
    gt_t, lens_t = pkls[727]['gt_test'], pkls[727]['lens_test']

    # ---------- 1) temperature scaling ----------
    def eval_T(logits, gt, lens, T, lam=0.0):
        lg = logits / T
        return evaluate(lg, gt, lens, 0.5, lam)

    T_grid = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5]
    for name, lv, lt, gtv, gtt, lnv, lnt in [
            ('single', None, None, gt_v, gt_t, lens_v, lens_t),
            ('ensemble', ens_val, ens_test, gt_v, gt_t, lens_v, lens_t)]:
        rows = []
        for T in T_grid:
            if name == 'single':
                mv = [eval_T(pkls[s]['logits_val'], gt_v, lens_v, T) for s in SEEDS]
                mt = [eval_T(pkls[s]['logits_test'], gt_t, lens_t, T) for s in SEEDS]
                vja = float(np.mean([m['jaccard'] for m in mv])); vddi = float(np.mean([m['ddi_rate'] for m in mv]))
                tja = float(np.mean([m['jaccard'] for m in mt])); tddi = float(np.mean([m['ddi_rate'] for m in mt]))
            else:
                mv = eval_T(lv, gtv, lnv, T); mt = eval_T(lt, gtt, lnt, T)
                vja, vddi, tja, tddi = mv['jaccard'], mv['ddi_rate'], mt['jaccard'], mt['ddi_rate']
            rows.append({'T': T, 'val_ja': vja, 'val_ddi': vddi, 'test_ja': tja, 'test_ddi': tddi})
        best = max([r for r in rows if r['val_ddi'] <= 0.06], key=lambda r: r['val_ja'])
        res[f'temperature_{name}'] = {'grid': rows, 'best': best}
        print(f'[stage0] temperature {name}: best T={best["T"]} val JA={best["val_ja"]:.4f} '
              f'test JA={best["test_ja"]:.4f} DDI={best["test_ddi"]:.4f}', flush=True)

    # ---------- 2) greedy model soup ----------
    model = build_p4(bundle, 'attn').to(DEV)
    soups = {}
    for s in SEEDS:
        r = json.load(open(os.path.join(CP, f'clean_attn.json'), encoding='utf-8'))
        ep_metrics = json.load(open(os.path.join(CP, f'epochs_attn_s{s}.json'), encoding='utf-8'))
        d = os.path.join(ROOT, 'MDGNet_release', 'saved', 'MDGNet_P4', f'attn_s{s}')
        saved = []
        for f in glob.glob(os.path.join(d, 'Epoch_*.model')):
            m = re.match(r'Epoch_(\d+)_', os.path.basename(f))
            if m and m.group(1) in ep_metrics:
                saved.append((int(m.group(1)), float(ep_metrics[m.group(1)]['jaccard'])))
        saved.sort(key=lambda x: -x[1])
        cand = [e for e, _ in saved[:8]]
        cur = [cand[0]]
        states = {e: torch.load(ckpt_path_for_epoch(d, e), map_location='cpu') for e in cand}
        def eval_set(eps):
            avg = {k: sum(states[e][k].float() for e in eps) / len(eps) for k in states[eps[0]].keys()}
            model.load_state_dict(avg); model.eval()
            lg, gt, lens = quiet_extract(model, val_pats)
            m = evaluate(lg, gt, lens, 0.5, 0.0)
            return float(m['jaccard']), float(m['ddi_rate']), lg
        best_ja, best_ddi, _ = eval_set(cur)
        improved = True
        while improved:
            improved = False
            for c in cand:
                if c in cur:
                    continue
                ja, ddi, _ = eval_set(cur + [c])
                if ja > best_ja + 1e-5:
                    best_ja, best_ddi = ja, ddi
                    cur = cur + [c]
                    improved = True
        # final: logits val/test for lambda sweep
        avg = {k: sum(states[e][k].float() for e in cur) / len(cur) for k in states[cur[0]].keys()}
        model.load_state_dict(avg); model.eval()
        lv, gtv_, lnv_ = quiet_extract(model, val_pats)
        lt, gtt_, lnt_ = quiet_extract(model, test_pats)
        rows = []
        for lam in LAMS:
            m = evaluate(lv, gtv_, lnv_, 0.5, lam)
            rows.append({'lam': lam, **{k: float(v) for k, v in m.items()}})
        best = None
        for rr in rows:
            if rr['ddi_rate'] <= 0.06 and (best is None or rr['jaccard'] > best['jaccard']):
                best = rr
        mt = evaluate(lt, gtt_, lnt_, 0.5, best['lam'])
        soups[str(s)] = {'epochs': cur, 'val_ja': best['jaccard'], 'val_ddi': best['ddi_rate'],
                         'lam': best['lam'], 'test': {k: float(v) for k, v in mt.items()}}
        print(f'[stage0] soup s{s}: epochs {cur} val JA={best["jaccard"]:.4f} '
              f'test JA={mt["jaccard"]:.4f} DDI={mt["ddi_rate"]:.4f}', flush=True)
    # mean over seeds
    res['greedy_soup'] = soups
    if soups:
        keys = ['jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med']
        res['greedy_soup_mean'] = {k: [float(np.mean([soups[str(s)]['test'][k] for s in SEEDS])),
                                       float(np.std([soups[str(s)]['test'][k] for s in SEEDS], ddof=1))] for k in keys}
        print('[stage0] soup mean', {k: round(res['greedy_soup_mean'][k][0], 4) for k in keys}, flush=True)

    # ---------- 3) multi-checkpoint logit ensemble (top-k saved epochs) ----------
    for k in (3, 5):
        seed_val_logits, seed_test_logits = [], []
        for s in SEEDS:
            ep_metrics = json.load(open(os.path.join(CP, f'epochs_attn_s{s}.json'), encoding='utf-8'))
            d = os.path.join(ROOT, 'MDGNet_release', 'saved', 'MDGNet_P4', f'attn_s{s}')
            saved = []
            for f in glob.glob(os.path.join(d, 'Epoch_*.model')):
                m = re.match(r'Epoch_(\d+)_', os.path.basename(f))
                if m and m.group(1) in ep_metrics:
                    saved.append((int(m.group(1)), float(ep_metrics[m.group(1)]['jaccard'])))
            saved.sort(key=lambda x: -x[1])
            eps = [e for e, _ in saved[:k]]
            lvs, lts = [], []
            for e in eps:
                sd = torch.load(ckpt_path_for_epoch(d, e), map_location='cpu')
                model.load_state_dict(sd); model.eval()
                lv, gtv_, lnv_ = quiet_extract(model, val_pats)
                lt, gtt_, lnt_ = quiet_extract(model, test_pats)
                lvs.append(lv); lts.append(lt)
            seed_val_logits.append(np.mean(np.stack(lvs, 0), axis=0))
            seed_test_logits.append(np.mean(np.stack(lts, 0), axis=0))
        ens_v = np.mean(np.stack(seed_val_logits, 0), axis=0)
        ens_t = np.mean(np.stack(seed_test_logits, 0), axis=0)
        rows = []
        for lam in LAMS:
            m = evaluate(ens_v, gt_v, lens_v, 0.5, lam)
            rows.append({'lam': lam, **{k: float(v) for k, v in m.items()}})
        best = None
        for rr in rows:
            if rr['ddi_rate'] <= 0.06 and (best is None or rr['jaccard'] > best['jaccard']):
                best = rr
        mt = evaluate(ens_t, gt_t, lens_t, 0.5, best['lam'])
        res[f'multickpt_ensemble_k{k}'] = {'lam': best['lam'], 'val': {kk: float(best[kk]) for kk in ['jaccard', 'ddi_rate']},
                                           'test': {kk: float(v) for kk, v in mt.items()}}
        print(f'[stage0] top-{k} checkpoint ensemble: lam={best["lam"]} val JA={best["jaccard"]:.4f} '
              f'test JA={mt["jaccard"]:.4f} DDI={mt["ddi_rate"]:.4f}', flush=True)

    # ---------- 4) greedy conflict-free decoding on ensemble SWA logits ----------
    rows = []
    for th in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
        pred = greedy_conflict_free(torch.tensor(ens_val), threshold=th)
        prob = sigmoid(ens_val)
        m = metrics_from_pred(pred, prob, gt_v, lens_v)
        rows.append({'th': th, **m})
    best = max([r for r in rows if r['ddi_rate'] <= 0.06], key=lambda r: r['jaccard'])
    pred_t = greedy_conflict_free(torch.tensor(ens_test), threshold=best['th'])
    mt = metrics_from_pred(pred_t, sigmoid(ens_test), gt_t, lens_t)
    res['greedy_conflict_free'] = {'grid': rows, 'best': best, 'test': mt}
    print(f'[stage0] greedy conflict-free: th={best["th"]} val JA={best["jaccard"]:.4f} '
          f'test JA={mt["jaccard"]:.4f} DDI={mt["ddi_rate"]:.4f}', flush=True)

    json.dump(res, open(os.path.join(OUT, 'stage0_results.json'), 'w', encoding='utf-8'), indent=1)
    print('[stage0] saved', os.path.join(OUT, 'stage0_results.json'), flush=True)


if __name__ == '__main__':
    main()
