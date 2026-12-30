# -*- coding: utf-8 -*-
"""缓存基线 MDGNet(sg_full) 在 data_eval / data_test 上每个就诊的预测 logits。

一次前向即可，不训练；后续推理期解码/重排实验直接在缓存上做（毫秒级网格搜索）。
输出：outputs/mdgnet_runs/decode_cache/baseline_s{seed}_{split}.pkl
  {'logits': float32 [n_visits, 131], 'gt': list[list[int]], 'patient_lens': [...], ...}

用法：
  python -B extract_logits.py --seed 727 --splits eval test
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

from exp_emb_dim import load_data, calc_ddi_rate
from util import multi_label_metric
from models import MDGNet

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
BASE_DIR = r'C:/Users/JUNFA/Desktop/LLMDGTN_重新跑数据/llmdgtn/saved'
OUT_DIR = r'C:/Users/JUNFA/CodeBuddy/20260505193136/outputs/mdgnet_runs/decode_cache'
BASE_METRICS = r'C:/Users/JUNFA/CodeBuddy/20260505193136/outputs/mdgnet_runs/baseline_test_metrics.json'


def build_base(bundle):
    return MDGNet(
        bundle['voc_size'], bundle['ehr_adj'], bundle['ddi_adj'], bundle['ddi_mask_H'],
        bundle['MPNNSet'], bundle['N_fingerprint'], bundle['average_projection'],
        emb_dim=512, device=DEVICE,
        use_llm=False, use_transformer=False,
        use_mol_agg=False, use_ddi_personal=False,
    )


def metrics_from_logits(logits, gt, ddi_adj, threshold=0.5):
    prob = 1.0 / (1.0 + np.exp(-logits))
    pred = (prob >= threshold).astype(np.float32)
    y_gt = np.zeros((len(gt), logits.shape[1]), dtype=np.float32)
    for i, g in enumerate(gt):
        y_gt[i, g] = 1
    ja, prauc, avg_p, avg_r, avg_f1 = multi_label_metric(y_gt, pred, prob)
    records = [[sorted(np.where(pred[i] == 1)[0].tolist())] for i in range(len(gt))]
    ddi = calc_ddi_rate(records, ddi_adj)
    return {'jaccard': float(ja), 'avg_f1': float(avg_f1), 'prauc': float(prauc),
            'ddi_rate': float(ddi), 'avg_med': float(pred.sum(1).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--splits', nargs='+', default=['eval', 'test'])
    args = ap.parse_args()

    bundle = load_data()
    saved_dir = os.path.join(BASE_DIR, f'LLMDGTN_512_sg_full_s{args.seed}')
    h = dill.load(open(os.path.join(saved_dir, 'history.pkl'), 'rb'))
    ja = np.array(h['ja'][:50])
    best_idx = int(np.argmax(ja))
    matches = sorted(glob.glob(os.path.join(saved_dir, f'Epoch_{best_idx}_*.model')))
    if matches:
        state = torch.load(matches[0], map_location='cpu')
        src = os.path.basename(matches[0])
    else:
        state = dill.load(open(os.path.join(saved_dir, 'checkpoint.pkl'), 'rb'))['model_state']
        src = 'checkpoint.pkl'
    print(f'[seed {args.seed}] best_epoch={best_idx+1} ({src})', flush=True)

    model = build_base(bundle)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    os.makedirs(OUT_DIR, exist_ok=True)
    base_ref = None
    if os.path.exists(BASE_METRICS):
        ref = json.load(open(BASE_METRICS, encoding='utf-8'))
        base_ref = next((r for r in ref['runs'] if r['seed'] == args.seed), None)

    for split in args.splits:
        data = bundle[f'data_{split}']
        logits_list, gts, lens = [], [], []
        with torch.no_grad():
            for step, patient in enumerate(data):
                lens.append(len(patient))
                for adm_idx, adm in enumerate(patient):
                    out, _ = model(patient[:adm_idx + 1])
                    logits_list.append(out.squeeze(0).detach().cpu().numpy().astype(np.float32))
                    gts.append(list(map(int, adm[2])))
                if step % 300 == 0:
                    print(f'  {split} {step}/{len(data)}', flush=True)
        logits = np.stack(logits_list)
        out_path = os.path.join(OUT_DIR, f'baseline_s{args.seed}_{split}.pkl')
        with open(out_path, 'wb') as f:
            pickle.dump({'logits': logits, 'gt': gts, 'patient_lens': lens,
                         'seed': args.seed, 'split': split, 'best_epoch': best_idx + 1,
                         'source': src}, f)
        m = metrics_from_logits(logits, gts, bundle['ddi_adj'])
        print(f'[seed {args.seed} {split}] n_visits={len(gts)} | JA={m["jaccard"]:.4f} '
              f'F1={m["avg_f1"]:.4f} PRAUC={m["prauc"]:.4f} DDI={m["ddi_rate"]:.5f} '
              f'Med={m["avg_med"]:.2f} -> {out_path}', flush=True)
        if split == 'test' and base_ref is not None:
            diff = abs(m['jaccard'] - base_ref['jaccard'])
            print(f'  check vs baseline_test_metrics: JA diff={diff:.2e} '
                  f'({"OK" if diff < 1e-6 else "MISMATCH"})', flush=True)


if __name__ == '__main__':
    main()
