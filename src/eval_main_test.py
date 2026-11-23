# -*- coding: utf-8 -*-
"""在主模型 best epoch 权重上，重新在 data_test 上评估（统一口径为 data_test）
复用 exp_emb_dim 的 load_data / eval_model 与 MDGNet 模型。
"""
import os, sys, glob
import numpy as np
import dill
import torch

sys.stdout.reconfigure(encoding='utf-8')

# 确保从 mdgnet 目录运行（相对路径依赖）
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from exp_emb_dim import load_data, eval_model, add_sparse_prior_guide_dp  # noqa
from models import MDGNet  # noqa

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
SEEDS = [727, 2023, 3407]
MODEL_NAMES = ['MDGNet_fixed512', 'MDGNet_fixed512_s2023', 'MDGNet_fixed512_s3407']

def main():
    bundle = load_data()
    ehr_adj = bundle['ehr_adj']
    ddi_adj = bundle['ddi_adj']
    ddi_mask_H = bundle['ddi_mask_H']
    data_test = bundle['data_test']
    MPNNSet = bundle['MPNNSet']
    N_fingerprint = bundle['N_fingerprint']
    average_projection = bundle['average_projection']
    voc_size = bundle['voc_size']

    # 对 test 加 prior guide（与维度实验一致）
    add_sparse_prior_guide_dp(data_test, '../data/mimic4_stats')

    results = []
    for seed, name in zip(SEEDS, MODEL_NAMES):
        saved_dir = os.path.join('saved', name)
        # 读 history，确定 data_eval 上 best epoch（前 50 epoch）
        h = dill.load(open(os.path.join(saved_dir, 'history.pkl'), 'rb'))
        ja = np.array(h['ja'][:50])
        best_epoch = int(np.argmax(ja))
        # 找该 epoch 的权重文件
        pattern = os.path.join(saved_dir, f'Epoch_{best_epoch}_*.model')
        matches = sorted(glob.glob(pattern))
        if not matches:
            # 文件名里的 epoch 可能从 0 开始；回退用 checkpoint
            print(f'{name}: 未找到 Epoch_{best_epoch} 权重，尝试 checkpoint')
            ckpt = dill.load(open(os.path.join(saved_dir, 'checkpoint.pkl'), 'rb'))
            state = ckpt['model_state']
        else:
            state = torch.load(matches[0], map_location='cpu')

        # 构建模型并加载权重
        model = MDGNet(voc_size, ehr_adj, ddi_adj, ddi_mask_H,
                        MPNNSet, N_fingerprint, average_projection,
                        emb_dim=512, device=DEVICE)
        model.load_state_dict(state)
        model.to(DEVICE)

        m = eval_model(model, data_test, voc_size, ddi_adj)
        results.append(m)
        print(f'{name}: best_epoch={best_epoch} | '
              f'JA={m["jaccard"]:.4f} F1={m["avg_f1"]:.4f} PRAUC={m["prauc"]:.4f} '
              f'DDI={m["ddi_rate"]:.5f} Med={m["avg_med"]:.2f}')
        del model
        torch.cuda.empty_cache()

    # 汇总 mean±std
    keys = [('jaccard', 'JA'), ('avg_f1', 'F1'), ('prauc', 'PRAUC'),
            ('ddi_rate', 'DDI'), ('avg_med', 'Med')]
    print('\n=== data_test 3 seeds 汇总 ===')
    for k, label in keys:
        vals = [r[k] for r in results]
        print(f'{label}: {np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}  ({[f"{v:.4f}" for v in vals]})')

if __name__ == '__main__':
    main()
