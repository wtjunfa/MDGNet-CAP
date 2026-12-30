# -*- coding: utf-8 -*-
"""缓存指定 checkpoint 文件在 data_eval / data_test 上的逐就诊 logits（用于快照集成探索）。

用法：
  python -B extract_logits_ckpt.py --ckpt <path.model> --tag s727_ep21 --splits eval test
"""
import os
import sys
import pickle
import argparse

import numpy as np
import torch

sys.stdout.reconfigure(encoding='utf-8')
SRC = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC)
sys.path.insert(0, SRC)

from exp_emb_dim import load_data
from extract_logits import build_base, DEVICE, OUT_DIR, metrics_from_logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, required=True)
    ap.add_argument('--tag', type=str, required=True)
    ap.add_argument('--splits', nargs='+', default=['eval', 'test'])
    args = ap.parse_args()

    bundle = load_data()
    state = torch.load(args.ckpt, map_location='cpu')
    model = build_base(bundle)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    os.makedirs(OUT_DIR, exist_ok=True)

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
        logits = np.stack(logits_list)
        out_path = os.path.join(OUT_DIR, f'ckpt_{args.tag}_{split}.pkl')
        with open(out_path, 'wb') as f:
            pickle.dump({'logits': logits, 'gt': gts, 'patient_lens': lens,
                         'tag': args.tag, 'split': split, 'ckpt': args.ckpt}, f)
        m = metrics_from_logits(logits, gts, bundle['ddi_adj'])
        print(f'[{args.tag} {split}] JA={m["jaccard"]:.4f} F1={m["avg_f1"]:.4f} '
              f'PRAUC={m["prauc"]:.4f} DDI={m["ddi_rate"]:.5f} Med={m["avg_med"]:.2f} -> {out_path}',
              flush=True)


if __name__ == '__main__':
    main()
