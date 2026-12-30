# -*- coding: utf-8 -*-
import os, sys, glob, re, pickle, json, argparse
import numpy as np, torch, torch.nn.functional as F, dill

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(1, PARENT)
from models import DNMDR
from util import buildMPNN
from unified_eval import load_base, evaluate, DEVICE, OUT, DATA

STATS = os.path.abspath(os.path.join(DATA, '..', 'train_stats'))


def add_prior(seqex_list):
    dm = pickle.load(open(os.path.join(STATS, 'dm_cond_probs.empirical.p'), 'rb'))
    md = pickle.load(open(os.path.join(STATS, 'md_cond_probs.empirical.p'), 'rb'))
    pm = pickle.load(open(os.path.join(STATS, 'pm_cond_probs.empirical.p'), 'rb'))
    mp = pickle.load(open(os.path.join(STATS, 'mp_cond_probs.empirical.p'), 'rb'))
    for seqex in seqex_list:
        for key in seqex:
            dx_ids, proc_idx, med_ids = key[0], key[1], key[2]
            indices_dpm, values_dpm = [], []
            for i, dx in enumerate(dx_ids):
                for med in med_ids:
                    indices_dpm.append((i, len(dx_ids) + len(proc_idx) + med))
                    values_dpm.append(dm.get(str(dx) + ',' + str(med), 0.0))
            for i, proc in enumerate(proc_idx):
                for med in med_ids:
                    indices_dpm.append((len(dx_ids) + i, len(dx_ids) + len(proc_idx) + med))
                    values_dpm.append(pm.get(str(proc) + ',' + str(med), 0.0))
            for med in med_ids:
                for j, dx in enumerate(dx_ids):
                    indices_dpm.append((len(dx_ids) + len(proc_idx) + med, j))
                    values_dpm.append(md.get(str(med) + ',' + str(dx), 0.0))
                for j, proc in enumerate(proc_idx):
                    indices_dpm.append((len(dx_ids) + len(proc_idx) + med, len(dx_ids) + j))
                    values_dpm.append(mp.get(str(med) + ',' + str(proc), 0.0))
            key.append(indices_dpm); key.append(values_dpm)
    return seqex_list


def run(base, ckpt, data=None):
    MPNNSet, N_fp, avg_proj = buildMPNN(base['molecule'], base['voc']['med_voc'].idx2word, 2, DEVICE)
    model = DNMDR(base['voc_size'], base['ehr_adj'], base['ddi_adj'], base['ddi_mask_H'], MPNNSet, N_fp, avg_proj,
                  emb_dim=64, device=DEVICE).to(DEVICE)
    sd = torch.load(ckpt, map_location='cpu')
    if 'model' in sd and isinstance(sd, dict) and not any(k.startswith('embeddings') for k in sd):
        sd = sd['model']
    model.load_state_dict(sd)
    model.eval()
    src_data = data if data is not None else base['eval']
    eval_data = []
    for p in src_data:
        pp = []
        for v in p:
            pp.append([list(v[0]), list(v[1]), list(v[2])])
        eval_data.append(pp)
    eval_data = add_prior(eval_data)
    preds = []
    for patient in eval_data:
        pat = []
        for adm_idx in range(len(patient)):
            adm = patient[adm_idx]
            y = np.zeros(base['voc_size'][2], dtype=np.float32); y[adm[2]] = 1
            with torch.no_grad():
                out = model(patient[:adm_idx + 1])
            logits = out[0].detach().cpu().numpy()[0]
            prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            pred = (prob >= 0.5).astype(np.float32)
            pat.append((y, pred, prob))
        preds.append(pat)
    return evaluate(preds, base)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    base = load_base()
    m, mv = run(base, args.ckpt)
    print(json.dumps({'model': 'DNMDR', 'seed': args.seed, 'patient': m, 'visit': mv}))
