# -*- coding: utf-8 -*-
"""在 data_test 上评估 6 个消融变体（统一口径为 data_test）"""
import os, sys, glob
import numpy as np
import dill
import torch

sys.stdout.reconfigure(encoding='utf-8')
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

from exp_emb_dim import load_data, eval_model, add_sparse_prior_guide_dp  # noqa
from models import MDGNet  # noqa

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
SEEDS = [727, 2023, 3407]

# 各变体的模型开关（BASE = 去 LLM/Transformer/mol_agg/ddi_personal）
BASE = dict(use_llm=False, use_transformer=False, use_mol_agg=False, use_ddi_personal=False)
VARIANTS = {
    'sg_full': dict(use_set_gen=True, use_mpnn=True, use_med_history=True),
    'sg_nosetgen': dict(use_set_gen=False, use_mpnn=True, use_med_history=True),
    'sg_nompnn': dict(use_set_gen=True, use_mpnn=False, use_med_history=True),
    'sg_noddi': dict(use_set_gen=True, use_mpnn=True, use_med_history=True),  # 结构同 sg_full，仅训练时无 DDI loss
    'sg_nomedhist': dict(use_set_gen=True, use_mpnn=True, use_med_history=False),
    'sg_nosetgen_nompnn': dict(use_set_gen=False, use_mpnn=False, use_med_history=True),
}

def build_model(bundle, variant):
    kw = dict(BASE)
    kw.update(VARIANTS[variant])
    return MDGNet(bundle['voc_size'], bundle['ehr_adj'], bundle['ddi_adj'], bundle['ddi_mask_H'],
                   bundle['MPNNSet'], bundle['N_fingerprint'], bundle['average_projection'],
                   emb_dim=512, device=DEVICE, **kw)

def main():
    bundle = load_data()
    data_test = bundle['data_test']
    add_sparse_prior_guide_dp(data_test, '../data/mimic4_stats')

    print(f'{"变体":<24} {"JA(mean±std)":<16} {"F1":<8} {"PRAUC":<8} {"DDI":<8} {"Med":<8}')
    print('-' * 80)

    for variant in VARIANTS:
        jas, f1s, praucs, ddis, meds = [], [], [], [], []
        for seed in SEEDS:
            saved_dir = os.path.join('saved', f'MDGNet_512_{variant}_s{seed}')
            if not os.path.exists(os.path.join(saved_dir, 'history.pkl')):
                continue
            h = dill.load(open(os.path.join(saved_dir, 'history.pkl'), 'rb'))
            ja = np.array(h['ja'][:50])
            best_epoch = int(np.argmax(ja))
            pattern = os.path.join(saved_dir, f'Epoch_{best_epoch}_*.model')
            matches = sorted(glob.glob(pattern))
            if not matches:
                ckpt = dill.load(open(os.path.join(saved_dir, 'checkpoint.pkl'), 'rb'))
                state = ckpt['model_state']
            else:
                state = torch.load(matches[0], map_location='cpu')

            model = build_model(bundle, variant)
            model.load_state_dict(state)
            model.to(DEVICE)
            m = eval_model(model, data_test, bundle['voc_size'], bundle['ddi_adj'])
            jas.append(m['jaccard']); f1s.append(m['avg_f1']); praucs.append(m['prauc'])
            ddis.append(m['ddi_rate']); meds.append(m['avg_med'])
            del model
            torch.cuda.empty_cache()

        if jas:
            print(f'{variant:<24} {np.mean(jas):.4f}±{np.std(jas,ddof=1):.4f}  '
                  f'{np.mean(f1s):.4f}±{np.std(f1s,ddof=1):.4f}  '
                  f'{np.mean(praucs):.4f}±{np.std(praucs,ddof=1):.4f}  '
                  f'{np.mean(ddis):.4f}±{np.std(ddis,ddof=1):.4f}  '
                  f'{np.mean(meds):.2f}±{np.std(meds,ddof=1):.2f}  ({len(jas)} seeds)')
        else:
            print(f'{variant:<24} 无结果')

if __name__ == '__main__':
    main()
