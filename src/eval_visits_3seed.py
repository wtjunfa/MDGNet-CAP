# -*- coding: utf-8 -*-
"""MDGNet 3 seeds 按就诊数分组评估（data_test，逐点1-10，取mean）"""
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

    ddi_A = bundle['ddi_adj']
    voc_size = bundle['voc_size']
    all_seed_results = {}

    for seed in [727, 2023, 3407]:
        saved_dir = f'saved/MDGNet_512_sg_full_s{seed}'
        h = dill.load(open(os.path.join(saved_dir, 'history.pkl'), 'rb'))
        ja = np.array(h['ja'][:50])
        best_epoch = int(np.argmax(ja))
        matches = sorted(glob.glob(os.path.join(saved_dir, f'Epoch_{best_epoch}_*.model')))
        state = torch.load(matches[0], map_location='cpu') if matches else dill.load(open(os.path.join(saved_dir, 'checkpoint.pkl'), 'rb'))['model_state']

        model = MDGNet(voc_size, bundle['ehr_adj'], bundle['ddi_adj'], bundle['ddi_mask_H'],
                        bundle['MPNNSet'], bundle['N_fingerprint'], bundle['average_projection'],
                        emb_dim=512, device=DEVICE,
                        use_llm=False, use_transformer=False, use_mol_agg=False, use_ddi_personal=False)
        model.load_state_dict(state)
        model.to(DEVICE)
        model.eval()

        def safe_seq(seq, mx):
            return [max(0, min(int(v), mx - 1)) for v in seq]

        groups = {n: [] for n in range(1, 11)}
        for patient in data_test:
            groups[min(len(patient), 10)].append(patient)

        results = {}
        for n in range(1, 11):
            patients = groups[n]
            if len(patients) < 3:
                results[n] = None
                continue
            y_gt_all, y_pred_all, y_prob_all, pred_records = [], [], [], []
            for patient in patients:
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
                    y_gt_all.append(gt); y_pred_all.append(pred); y_prob_all.append(prob)
                    pred_records.append(np.where(pred == 1)[0])
            ja_, prauc, ap, ar, f1 = multi_label_metric(np.array(y_gt_all), np.array(y_pred_all), np.array(y_prob_all))
            ddi = calc_ddi_rate(pred_records, ddi_A)
            results[n] = {'jaccard': ja_, 'f1': f1, 'prauc': prauc, 'ddi': ddi, 'count': len(patients)}
        all_seed_results[seed] = results
        print(f'seed {seed} 完成')

    # 3 seeds 平均
    final = {}
    for n in range(1, 11):
        jas = [all_seed_results[s][n]['jaccard'] for s in [727, 2023, 3407] if all_seed_results[s][n]]
        f1s = [all_seed_results[s][n]['f1'] for s in [727, 2023, 3407] if all_seed_results[s][n]]
        prs = [all_seed_results[s][n]['prauc'] for s in [727, 2023, 3407] if all_seed_results[s][n]]
        dds = [all_seed_results[s][n]['ddi'] for s in [727, 2023, 3407] if all_seed_results[s][n]]
        if jas:
            final[n] = {'jaccard': float(np.mean(jas)), 'f1': float(np.mean(f1s)),
                        'prauc': float(np.mean(prs)), 'ddi': float(np.mean(dds)),
                        'count': all_seed_results[727][n]['count']}
            print(f'visits={n}: JA={final[n]["jaccard"]:.4f} F1={final[n]["f1"]:.4f} PRAUC={final[n]["prauc"]:.4f} DDI={final[n]["ddi"]:.4f} (n={final[n]["count"]})')

    dill.dump(final, open('saved/mdgnet_visits_3seed.pkl', 'wb'))
    print('已保存 saved/mdgnet_visits_3seed.pkl')

if __name__ == '__main__':
    main()
