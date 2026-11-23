# -*- coding: utf-8 -*-
"""SafeDrug 按就诊数分组评估"""
import os, sys, dill, numpy as np, torch
import torch.nn.functional as F
sys.stdout.reconfigure(encoding='utf-8')
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from models import SafeDrugModel
from util import buildMPNN

datadir = r'C:/Users/JUNFA/Desktop/MDGNet_重新跑数据/data/mimic-iv/'
device = torch.device('cuda:0')

ehr_adj = np.array(dill.load(open(os.path.join(datadir, 'ehr_adj_final.pkl'), 'rb')))
ddi_adj = np.array(dill.load(open(os.path.join(datadir, 'ddi_A_final.pkl'), 'rb')))
ddi_mask_H = dill.load(open(os.path.join(datadir, 'ddi_mask_H.pkl'), 'rb'))
data = dill.load(open(os.path.join(datadir, 'records_final.pkl'), 'rb'))
molecule = dill.load(open(os.path.join(datadir, 'atc3toSMILES.pkl'), 'rb'))
voc = dill.load(open(os.path.join(datadir, 'voc_final.pkl'), 'rb'))
diag_voc, pro_voc, med_voc = voc['diag_voc'], voc['pro_voc'], voc['med_voc']

np.random.seed(1029)
np.random.shuffle(data)
split_point = int(len(data) * 2 / 3)
eval_len = int(len(data[split_point:]) / 2)
data_test = data[split_point:split_point + eval_len]

MPNNSet, N_fingerprint, average_projection = buildMPNN(molecule, med_voc.idx2word, 2, device)
voc_size = (len(diag_voc.idx2word), len(pro_voc.idx2word), len(med_voc.idx2word))

model = SafeDrugModel(voc_size, ddi_adj, ddi_mask_H, MPNNSet, N_fingerprint, average_projection, emb_dim=64, device=device)
state = torch.load(open('saved/SafeDrug/best.model', 'rb'), map_location='cpu')
model.load_state_dict(state)
model.to(device)
model.eval()

def safe_seq(seq, mx):
    return [max(0, min(int(v), mx - 1)) for v in seq]

def calc_ddi(preds):
    c, t = 0, 0
    for meds in preds:
        meds = list(set(meds))
        for i in range(len(meds)):
            for j in range(i + 1, len(meds)):
                t += 1
                if ddi_adj[meds[i], meds[j]] == 1:
                    c += 1
    return c / t if t else 0.0

groups = {n: [] for n in range(1, 11)}
for p in data_test:
    groups[min(len(p), 10)].append(p)

results = {}
for n in range(1, 11):
    ps = groups[n]
    if len(ps) < 3:
        results[n] = None
        continue
    yg, yp, ypr, preds = [], [], [], []
    for p in ps:
        for vidx, adm in enumerate(p):
            seq = p[:vidx + 1]
            for i, a in enumerate(seq):
                seq[i] = [safe_seq(a[0], voc_size[0]), safe_seq(a[1], voc_size[1]),
                          safe_seq(a[2], voc_size[2]),
                          a[3] if len(a) > 3 else [], a[4] if len(a) > 4 else []]
            gt = np.zeros(voc_size[2])
            for it in adm[2]:
                gt[it] = 1
            with torch.no_grad():
                out, _ = model(seq)
            prob = torch.sigmoid(out).detach().cpu().numpy()[0]
            pred = (prob >= 0.5).astype(int)
            yg.append(gt); yp.append(pred); ypr.append(prob)
            preds.append(np.where(pred == 1)[0])
    yg = np.array(yg); yp = np.array(yp); ypr = np.array(ypr)
    ja_l, f1_l, pr_l = [], [], []
    for i in range(yg.shape[0]):
        gt = yg[i].astype(bool); pd = yp[i].astype(bool)
        inter = int((gt & pd).sum()); union = int((gt | pd).sum())
        ja_l.append(inter / max(union, 1))
        prec = inter / max(int(pd.sum()), 1); rec = inter / max(int(gt.sum()), 1)
        f1_l.append(2 * prec * rec / max(prec + rec, 1e-9))
        if gt.sum() == 0:
            pr_l.append(0); continue
        order = np.argsort(ypr[i])[::-1]
        tp, fp, ap, prev = 0, 0, 0.0, 0.0
        for idx in order:
            if gt[idx]: tp += 1
            else: fp += 1
            ri = tp / gt.sum(); pi = tp / (tp + fp)
            ap += pi * (ri - prev); prev = ri
        pr_l.append(ap)
    results[n] = {'jaccard': float(np.mean(ja_l)), 'f1': float(np.mean(f1_l)), 'prauc': float(np.mean(pr_l)), 'ddi': calc_ddi(preds)}
    print(f'SafeDrug visits={n}: JA={results[n]["jaccard"]:.4f} F1={results[n]["f1"]:.4f} PRAUC={results[n]["prauc"]:.4f} DDI={results[n]["ddi"]:.4f} (n={len(ps)})')

dill.dump(results, open('saved/safedrug_visits_group.pkl', 'wb'))
print('已保存 saved/safedrug_visits_group.pkl')
