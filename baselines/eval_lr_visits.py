# -*- coding: utf-8 -*-
"""LR 按就诊数分组评估（重新训练 sklearn LR + 逐 visit 分组）"""
import os, sys, dill, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from util import multi_label_metric

sys.stdout.reconfigure(encoding='utf-8')
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

datadir = r'C:/Users/JUNFA/Desktop/MDGNet_重新跑数据/data/mimic-iv/'
data = dill.load(open(os.path.join(datadir, 'records_final.pkl'), 'rb'))
voc = dill.load(open(os.path.join(datadir, 'voc_final.pkl'), 'rb'))
diag_voc, pro_voc, med_voc = voc['diag_voc'], voc['pro_voc'], voc['med_voc']
i1_len = len(diag_voc.idx2word)
i2_len = len(pro_voc.idx2word)
out_len = len(med_voc.idx2word)

np.random.seed(727)
np.random.shuffle(data)
split_point = int(len(data) * 2 / 3)
data_train = data[:split_point]
eval_len = int(len(data[split_point:]) / 2)
data_test = data[split_point:split_point + eval_len]

def build_xy(patients):
    X, y = [], []
    for p in patients:
        for visit in p:
            mh = np.zeros(i1_len + i2_len)
            mh[visit[0]] = 1
            mh[np.array(visit[1]) + i1_len] = 1
            o = np.zeros(out_len)
            o[visit[2]] = 1
            X.append(mh); y.append(o)
    return np.array(X), np.array(y)

print('训练 LR ...')
X_train, y_train = build_xy(data_train)
clf = OneVsRestClassifier(LogisticRegression(max_iter=1000))
clf.fit(X_train, y_train)
print('训练完成')

ddi_A = np.array(dill.load(open(os.path.join(datadir, 'ddi_A_final.pkl'), 'rb')))

def calc_ddi(preds):
    c, t = 0, 0
    for meds in preds:
        meds = list(set(meds))
        for i in range(len(meds)):
            for j in range(i + 1, len(meds)):
                t += 1
                if ddi_A[meds[i], meds[j]] == 1:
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
        for visit in p:
            mh = np.zeros(i1_len + i2_len)
            mh[visit[0]] = 1
            mh[np.array(visit[1]) + i1_len] = 1
            prob = clf.predict_proba([mh])[0]  # shape (131,)，正类概率
            pred = clf.predict([mh])[0]  # shape (131,)，二值
            gt = np.zeros(out_len); gt[visit[2]] = 1
            yg.append(gt); yp.append(pred); ypr.append(prob)
            preds.append(np.where(pred == 1)[0])
    yg = np.array(yg); yp = np.array(yp); ypr = np.array(ypr)
    # 手动计算（避免 sklearn 边界报错）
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
            rec_i = tp / gt.sum(); prec_i = tp / (tp + fp)
            ap += prec_i * (rec_i - prev); prev = rec_i
        pr_l.append(ap)
    ja = float(np.mean(ja_l)); f1 = float(np.mean(f1_l)); prauc = float(np.mean(pr_l))
    ddi = calc_ddi(preds)
    results[n] = {'jaccard': ja, 'f1': f1, 'prauc': prauc, 'ddi': ddi}
    print(f'LR visits={n}: JA={ja:.4f} F1={f1:.4f} PRAUC={prauc:.4f} DDI={ddi:.4f} (n={len(ps)})')

dill.dump(results, open('saved/lr_visits_group.pkl', 'wb'))
print('已保存 saved/lr_visits_group.pkl')
