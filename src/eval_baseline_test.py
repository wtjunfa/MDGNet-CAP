# -*- coding: utf-8 -*-
"""在统一 data_test 口径上评估原 MDGNet(sg_full) 3 个种子的 best 权重（基线对照）。

基线权重来自同数据（md5 一致）同代码的旧训练目录（只读访问），best epoch 由
history.pkl 中验证集 Jaccard 最大者确定，与 exp_emb_dim.py / eval_sg_test.py 口径一致。
"""
import os
import sys
import json
import glob

import numpy as np
import dill
import torch

sys.stdout.reconfigure(encoding='utf-8')
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC_DIR)
sys.path.insert(0, SRC_DIR)

from exp_emb_dim import load_data, eval_model
from models import MDGNet

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
SEEDS = [727, 2023, 3407]
BASE_DIR = r'C:/Users/JUNFA/Desktop/LLMDGTN_重新跑数据/llmdgtn/saved'
OUT_PATH = r'C:/Users/JUNFA/CodeBuddy/20260505193136/outputs/mdgnet_runs/baseline_test_metrics.json'


def build_base(voc_size, ehr_adj, ddi_adj, ddi_mask_H, MPNNSet, N_fingerprint, average_projection, emb_dim=512):
    return MDGNet(
        voc_size, ehr_adj, ddi_adj, ddi_mask_H,
        MPNNSet, N_fingerprint, average_projection,
        emb_dim=emb_dim, device=DEVICE,
        use_llm=False, use_transformer=False,
        use_mol_agg=False, use_ddi_personal=False,
    )


def main():
    bundle = load_data()
    data_test = bundle['data_test']

    results = []
    for seed in SEEDS:
        saved_dir = os.path.join(BASE_DIR, f'LLMDGTN_512_sg_full_s{seed}')
        h = dill.load(open(os.path.join(saved_dir, 'history.pkl'), 'rb'))
        ja = np.array(h['ja'][:50])
        best_idx = int(np.argmax(ja))
        matches = sorted(glob.glob(os.path.join(saved_dir, f'Epoch_{best_idx}_*.model')))
        if matches:
            state = torch.load(matches[0], map_location='cpu')
            src = os.path.basename(matches[0])
        else:
            ckpt = dill.load(open(os.path.join(saved_dir, 'checkpoint.pkl'), 'rb'))
            state = ckpt['model_state']
            src = 'checkpoint.pkl'

        model = build_base(bundle['voc_size'], bundle['ehr_adj'], bundle['ddi_adj'],
                           bundle['ddi_mask_H'], bundle['MPNNSet'],
                           bundle['N_fingerprint'], bundle['average_projection'])
        model.load_state_dict(state)
        model.to(DEVICE)
        m = eval_model(model, data_test, bundle['voc_size'], bundle['ddi_adj'])
        m = {k: float(v) for k, v in m.items()}
        m.update({'seed': seed, 'best_epoch': best_idx + 1, 'eval_ja_best': float(ja[best_idx]),
                  'source': src})
        results.append(m)
        print(f"[baseline s{seed}] best_epoch={best_idx+1} ({src}) | JA={m['jaccard']:.4f} "
              f"F1={m['avg_f1']:.4f} PRAUC={m['prauc']:.4f} DDI={m['ddi_rate']:.5f} Med={m['avg_med']:.2f}")
        del model
        torch.cuda.empty_cache()

    summary = {}
    for k in ['jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med', 'avg_p', 'avg_r']:
        vals = [r[k] for r in results]
        summary[k] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=1)), 'values': vals}
    out = {'variant': 'mpnn_only (original MDGNet sg_full)', 'split': 'data_test (1506 patients)',
           'seeds': SEEDS, 'runs': results, 'summary': summary}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('\n=== baseline data_test 3 seeds ===')
    for k, label in [('jaccard', 'JA'), ('avg_f1', 'F1'), ('prauc', 'PRAUC'),
                     ('ddi_rate', 'DDI'), ('avg_med', 'Med')]:
        s = summary[k]
        print(f"{label}: {s['mean']:.4f} ± {s['std']:.4f}  ({[round(v, 4) for v in s['values']]})")
    print(f"saved: {OUT_PATH}")


if __name__ == '__main__':
    main()
