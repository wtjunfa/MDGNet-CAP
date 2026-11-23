# -*- coding: utf-8 -*-
"""按就诊数（1~10 逐点）评估 MDGNet 的 Jaccard/F1/PRAUC/DDI，供 Fig 4 用"""
import os, sys, glob
import numpy as np
import dill
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding='utf-8')
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

from exp_emb_dim import load_data, add_sparse_prior_guide_dp  # noqa
from models import MDGNet  # noqa
from exp_emb_dim import multi_label_metric  # noqa

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def calc_ddi_rate(pred_records, ddi_mat):
    ddi_cnt, pair_cnt = 0, 0
    for meds in pred_records:
        meds = list(set(meds))
        for i in range(len(meds)):
            for j in range(i + 1, len(meds)):
                pair_cnt += 1
                if ddi_mat[meds[i], meds[j]] == 1:
                    ddi_cnt += 1
    return ddi_cnt / pair_cnt if pair_cnt > 0 else 0.0

def main():
    bundle = load_data()
    data_test = bundle['data_test']
    add_sparse_prior_guide_dp(data_test, '../data/mimic4_stats')

    saved_dir = 'saved/MDGNet_512_sg_full_s727'
    h = dill.load(open(os.path.join(saved_dir, 'history.pkl'), 'rb'))
    ja = np.array(h['ja'][:50])
    best_epoch = int(np.argmax(ja))
    matches = sorted(glob.glob(os.path.join(saved_dir, f'Epoch_{best_epoch}_*.model')))
    state = torch.load(matches[0], map_location='cpu') if matches else dill.load(open(os.path.join(saved_dir, 'checkpoint.pkl'), 'rb'))['model_state']

    model = MDGNet(bundle['voc_size'], bundle['ehr_adj'], bundle['ddi_adj'], bundle['ddi_mask_H'],
                    bundle['MPNNSet'], bundle['N_fingerprint'], bundle['average_projection'],
                    emb_dim=512, device=DEVICE,
                    use_llm=False, use_transformer=False, use_mol_agg=False, use_ddi_personal=False)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    def safe_seq(seq, mx):
        return [max(0, min(int(v), mx - 1)) for v in seq]

    # 按患者 visit 数分组（1~10）
    groups = {n: [] for n in range(1, 11)}
    for patient in data_test:
        n = min(len(patient), 10)
        groups[n].append(patient)

    ddi_A = bundle['ddi_adj']
    voc_size = bundle['voc_size']
    results = {}
    for n in range(1, 11):
        patients = groups[n]
        if len(patients) < 3:
            results[n] = None
            continue
        y_gt_all, y_pred_all, y_prob_all, pred_records = [], [], [], []
        for patient in patients:
            y_gt_p, y_pred_p, y_prob_p = [], [], []
            for vidx, adm in enumerate(patient):
                seq_input = patient[:vidx + 1]
                for i, a in enumerate(seq_input):
                    seq_input[i] = [safe_seq(a[0], voc_size[0]), safe_seq(a[1], voc_size[1]),
                                    safe_seq(a[2], voc_size[2]),
                                    a[3] if len(a) > 3 else [], a[4] if len(a) > 4 else []]
                gt = np.zeros(voc_size[2])
                for it in adm[2]:
                    gt[it] = 1
                with torch.no_grad():
                    result, _ = model(seq_input)
                prob = torch.sigmoid(result).squeeze(0).cpu().numpy()
                pred = (prob >= 0.5).astype(int)
                y_gt_p.append(gt); y_pred_p.append(pred); y_prob_p.append(prob)
                pred_records.append(np.where(pred == 1)[0])
            y_gt_all.append(np.array(y_gt_p)); y_pred_all.append(np.array(y_pred_p)); y_prob_all.append(np.array(y_prob_p))
        ja_, prauc, ap, ar, f1 = multi_label_metric(np.concatenate(y_gt_all), np.concatenate(y_pred_all), np.concatenate(y_prob_all))
        ddi = calc_ddi_rate(pred_records, ddi_A)
        results[n] = {'jaccard': ja_, 'f1': f1, 'prauc': prauc, 'ddi': ddi, 'count': len(patients)}
        print(f'visits={n}: JA={ja_:.4f} F1={f1:.4f} PRAUC={prauc:.4f} DDI={ddi:.4f} (n={len(patients)})')

    dill.dump(results, open('saved/mdgnet_visits_group.pkl', 'wb'))
    print('已保存 saved/mdgnet_visits_group.pkl')

if __name__ == '__main__':
    main()
