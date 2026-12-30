# -*- coding: utf-8 -*-
"""Unified patient-level evaluation of baseline models on the MDGNet validation split."""
import os, sys, json, glob, re, pickle, argparse
import numpy as np
import torch
import torch.nn.functional as F
import dill

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.path.join(ROOT, 'MDGNet_release', 'data', 'mimic-iv')
OUT = os.path.join(ROOT, 'outputs', 'mdgnet_runs', 'baseline_unified')
sys.path.insert(0, HERE)
os.chdir(HERE)

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def load_base():
    data = dill.load(open(os.path.join(DATA, 'records_final.pkl'), 'rb'))
    voc = dill.load(open(os.path.join(DATA, 'voc_final.pkl'), 'rb'))
    ehr_adj = np.array(dill.load(open(os.path.join(DATA, 'ehr_adj_final.pkl'), 'rb')))
    ddi_adj = np.array(dill.load(open(os.path.join(DATA, 'ddi_A_final.pkl'), 'rb')))
    ddi_mask_H = dill.load(open(os.path.join(DATA, 'ddi_mask_H.pkl'), 'rb'))
    molecule = dill.load(open(os.path.join(DATA, 'atc3toSmiles.pkl'), 'rb')) if os.path.exists(os.path.join(DATA, 'atc3toSmiles.pkl')) else dill.load(open(os.path.join(DATA, 'atc3toSMILES.pkl'), 'rb'))
    sp = int(len(data) * 2 / 3)
    ev = int(len(data[sp:]) / 2)
    return dict(data=data, train=data[:sp], test=data[sp:sp + ev], eval=data[sp + ev:],
                voc=voc, ehr_adj=ehr_adj, ddi_adj=ddi_adj, ddi_mask_H=ddi_mask_H, molecule=molecule,
                voc_size=(len(voc['diag_voc'].idx2word), len(voc['pro_voc'].idx2word), len(voc['med_voc'].idx2word)))


def visit_metrics(pred_bin, prob, y_gt, ddi_adj):
    inter = (pred_bin * y_gt).sum(1)
    ps = pred_bin.sum(1); gs = y_gt.sum(1)
    union = ps + gs - inter
    ja = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    prc = np.where(ps > 0, inter / np.maximum(ps, 1e-12), 0.0)
    rec = np.where(gs > 0, inter / np.maximum(gs, 1e-12), 0.0)
    den = prc + rec
    f1 = np.where(den > 0, 2 * prc * rec / np.maximum(den, 1e-12), 0.0)
    order = np.argsort(-prob, axis=1)
    y_sorted = np.take_along_axis(y_gt, order, axis=1)
    cum_tp = np.cumsum(y_sorted, axis=1)
    ranks = np.arange(1, prob.shape[1] + 1, dtype=np.float32)[None, :]
    ap = ((cum_tp / ranks) * y_sorted).sum(1) / np.maximum(gs, 1e-12)
    n = pred_bin.shape[0]
    ddi_cnt = np.zeros(n); pair_cnt = np.zeros(n)
    for i in range(n):
        meds = np.flatnonzero(pred_bin[i] > 0)
        k = len(meds)
        if k > 1:
            sub = ddi_adj[np.ix_(meds, meds)]
            ddi_cnt[i] = float(sub[np.triu_indices(k, 1)].sum())
            pair_cnt[i] = k * (k - 1) / 2.0
    return dict(ja=ja, f1=f1, ap=ap, ddi=ddi_cnt, pairs=pair_cnt, med=ps.astype(float))


def patient_agg(vm, lens):
    def pmean(arr):
        out, idx = [], 0
        for n in lens:
            out.append(arr[idx:idx + n].mean()); idx += n
        return np.array(out)
    p_ja, p_f1, p_ap, p_med = pmean(vm['ja']), pmean(vm['f1']), pmean(vm['ap']), pmean(vm['med'])
    return dict(jaccard=float(p_ja.mean()), avg_f1=float(p_f1.mean()), prauc=float(p_ap.mean()),
                ddi_rate=float(vm['ddi'].sum() / vm['pairs'].sum()) if vm['pairs'].sum() > 0 else 0.0,
                avg_med=float(vm['med'].mean()))


def evaluate(preds, base):
    """preds: list over patients of list over visits of (y_gt_vec, y_pred_bin, y_prob)."""
    gt, pred, prob, lens = [], [], [], []
    for pat in preds:
        lens.append(len(pat))
        for y, p, q in pat:
            gt.append(y); pred.append(p); prob.append(q)
    gt = np.array(gt, dtype=np.float32); pred = np.array(pred, dtype=np.float32); prob = np.array(prob, dtype=np.float32)
    vm = visit_metrics(pred, prob, gt, base['ddi_adj'])
    m = patient_agg(vm, lens)
    m_visit = dict(jaccard=float(vm['ja'].mean()), avg_f1=float(vm['f1'].mean()), prauc=float(vm['ap'].mean()),
                   ddi_rate=m['ddi_rate'], avg_med=float(vm['med'].mean()))
    return m, m_visit


def collect_standard(eval_fn, data, voc_size, **kw):
    preds = []
    for patient in data:
        pat = []
        for adm_idx in range(len(patient)):
            adm = patient[adm_idx]
            y = np.zeros(voc_size[2], dtype=np.float32); y[adm[2]] = 1
            logits = eval_fn(patient[:adm_idx + 1], **kw)
            prob = 1 / (1 + np.exp(-logits))
            pred = (prob >= kw.get('threshold', 0.5)).astype(np.float32)
            pat.append((y, pred, prob))
        preds.append(pat)
    return preds
