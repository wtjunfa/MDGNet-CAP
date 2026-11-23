# -*- coding: utf-8 -*-
"""在组合生成 sg_full 的 best epoch 权重上，重新在 data_test 上评估（统一口径）"""
import os, sys, glob
import numpy as np
import dill
import torch

sys.stdout.reconfigure(encoding='utf-8')
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from exp_emb_dim import load_data, eval_model, add_sparse_prior_guide_dp  # noqa
from models import MDGNet  # noqa

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
SEEDS = [727, 2023, 3407]
MODEL_NAMES = ['MDGNet_512_sg_full_s727', 'MDGNet_512_sg_full_s2023', 'MDGNet_512_sg_full_s3407']

def build_model(voc_size, ehr_adj, ddi_adj, ddi_mask_H, MPNNSet, N_fingerprint, average_projection):
    # 与 sg_full 训练时一致的开关：去 LLM/Transformer/mol_agg/ddi_personal，含组合生成(默认) + MPNN(默认)
    return MDGNet(voc_size, ehr_adj, ddi_adj, ddi_mask_H,
                   MPNNSet, N_fingerprint, average_projection,
                   emb_dim=512, device=DEVICE,
                   use_llm=False, use_transformer=False,
                   use_mol_agg=False, use_ddi_personal=False)

def main():
    bundle = load_data()
    data_test = bundle['data_test']
    add_sparse_prior_guide_dp(data_test, '../data/mimic4_stats')

    results = []
    for seed, name in zip(SEEDS, MODEL_NAMES):
        saved_dir = os.path.join('saved', name)
        h = dill.load(open(os.path.join(saved_dir, 'history.pkl'), 'rb'))
        ja = np.array(h['ja'][:50])
        best_epoch = int(np.argmax(ja))
        pattern = os.path.join(saved_dir, f'Epoch_{best_epoch}_*.model')
        matches = sorted(glob.glob(pattern))
        if not matches:
            ckpt = dill.load(open(os.path.join(saved_dir, 'checkpoint.pkl'), 'rb'))
            state = ckpt['model_state']
            print(f'{name}: 用 checkpoint 权重')
        else:
            state = torch.load(matches[0], map_location='cpu')

        model = build_model(bundle['voc_size'], bundle['ehr_adj'], bundle['ddi_adj'],
                            bundle['ddi_mask_H'], bundle['MPNNSet'],
                            bundle['N_fingerprint'], bundle['average_projection'])
        model.load_state_dict(state)
        model.to(DEVICE)

        m = eval_model(model, data_test, bundle['voc_size'], bundle['ddi_adj'])
        results.append(m)
        print(f'{name}: best_epoch={best_epoch} | JA={m["jaccard"]:.4f} F1={m["avg_f1"]:.4f} '
              f'PRAUC={m["prauc"]:.4f} DDI={m["ddi_rate"]:.5f} Med={m["avg_med"]:.2f}')
        del model
        torch.cuda.empty_cache()

    print('\n=== sg_full data_test 3 seeds 汇总 ===')
    keys = [('jaccard', 'JA'), ('avg_f1', 'F1'), ('prauc', 'PRAUC'),
            ('ddi_rate', 'DDI'), ('avg_med', 'Med')]
    for k, label in keys:
        vals = [r[k] for r in results]
        print(f'{label}: {np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}  ({[f"{v:.4f}" for v in vals]})')

if __name__ == '__main__':
    main()
