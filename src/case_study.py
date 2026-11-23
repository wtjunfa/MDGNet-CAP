# -*- coding: utf-8 -*-
"""Fig 7/8 case study：Top-30 推荐药物（红=实际开药，蓝=推荐未开）"""
import os, sys, glob
import numpy as np
import dill
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding='utf-8')
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

from exp_emb_dim import load_data  # noqa
from models import MDGNet  # noqa

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def build_model(bundle):
    return MDGNet(bundle['voc_size'], bundle['ehr_adj'], bundle['ddi_adj'], bundle['ddi_mask_H'],
                   bundle['MPNNSet'], bundle['N_fingerprint'], bundle['average_projection'],
                   emb_dim=512, device=DEVICE,
                   use_llm=False, use_transformer=False, use_mol_agg=False, use_ddi_personal=False)

def main():
    bundle = load_data()
    data_test = bundle['data_test']
    voc = dill.load(open('../data/mimic-iv/voc_final.pkl', 'rb'))
    med_iw = voc['med_voc'].idx2word  # idx -> ATC code

    saved_dir = 'saved/MDGNet_512_sg_full_s727'
    h = dill.load(open(os.path.join(saved_dir, 'history.pkl'), 'rb'))
    ja = np.array(h['ja'][:50])
    best_epoch = int(np.argmax(ja))
    pattern = os.path.join(saved_dir, f'Epoch_{best_epoch}_*.model')
    matches = sorted(glob.glob(pattern))
    if matches:
        state = torch.load(matches[0], map_location='cpu')
    else:
        state = dill.load(open(os.path.join(saved_dir, 'checkpoint.pkl'), 'rb'))['model_state']

    model = build_model(bundle)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    # 病例：patient 1 = 第一个有 >=3 visit 的患者（visit 3）；patient 2 = 第一个有 >=1 visit 的患者（visit 1）
    p1 = next(i for i, p in enumerate(data_test) if len(p) >= 3)
    p2 = next(i for i, p in enumerate(data_test) if len(p) >= 1 and i != p1)
    cases = [('patient_1_visit3', p1, 2), ('patient_2_visit1', p2, 0)]
    for tag, pidx, vidx in cases:
        patient = data_test[pidx]
        if vidx >= len(patient):
            print(f'{tag}: 患者只有 {len(patient)} 个 visit，跳过')
            continue
        seq_input = patient[:vidx + 1]
        # 规范化（与训练一致）
        def safe_seq(seq, mx):
            return [max(0, min(int(v), mx - 1)) for v in seq]
        for i, adm in enumerate(seq_input):
            seq_input[i] = [
                safe_seq(adm[0], bundle['voc_size'][0]),
                safe_seq(adm[1], bundle['voc_size'][1]),
                safe_seq(adm[2], bundle['voc_size'][2]),
                adm[3] if len(adm) > 3 else [],
                adm[4] if len(adm) > 4 else [],
            ]
        gt = set(seq_input[-1][2])  # 当前 visit 实际药物
        with torch.no_grad():
            result, _ = model(seq_input)
        logits = result.squeeze(0).cpu().numpy()  # [med_num] 预测 logit
        # top-30 按 logit 降序
        top_idx = np.argsort(logits)[::-1][:30]
        print(f'\n=== {tag}（GT 药物数 {len(gt)}）===')
        rows = []
        for i in top_idx:
            atc = med_iw[i]
            is_gt = i in gt
            rows.append((atc, logits[i], is_gt))
            flag = 'GT' if is_gt else '  '
            print(f'  {flag} {atc}: {logits[i]:.4f}')
        # 保存数据供画图
        dill.dump({'tag': tag, 'rows': rows}, open(f'saved/case_{tag}.pkl', 'wb'))

if __name__ == '__main__':
    main()
