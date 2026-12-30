# -*- coding: utf-8 -*-
"""Evaluate existing baseline checkpoints with the MDGNet patient-level protocol."""
import os, sys, json, glob, re, argparse, time
import numpy as np
import torch
import torch.nn.functional as F
import dill

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_eval import load_base, collect_standard, evaluate, DEVICE, OUT, DATA

DESK = r'C:/Users/JUNFA/Desktop/LLMDGTN_重新跑数据/baselines'
SAVED = os.path.join(DESK, 'baselines', 'saved')
DNMDR_SAVED = os.path.join(DESK, 'dnmdr', 'saved')

def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

def eval_standard(forward, data, voc_size, threshold=0.5, tuple_out=True):
    preds = []
    for patient in data:
        pat = []
        for adm_idx in range(len(patient)):
            adm = patient[adm_idx]
            y = np.zeros(voc_size[2], dtype=np.float32); y[adm[2]] = 1
            with torch.no_grad():
                out = forward(patient[:adm_idx + 1])
            if tuple_out:
                out = out[0]
            logits = out.detach().cpu().numpy()[0]
            prob = sigmoid_np(logits)
            pred = (prob >= threshold).astype(np.float32)
            pat.append((y, pred, prob))
        preds.append(pat)
    return preds

def best_epoch_file(d, pattern=r'JA_([0-9.]+)'):
    fs = glob.glob(os.path.join(d, '*.model'))
    return max(fs, key=lambda f: float(re.search(pattern, os.path.basename(f)).group(1)))

def run_gamenet(base, ckpt, seed, data=None):
    from models import GAMENet
    model = GAMENet(base['voc_size'], base['ehr_adj'], base['ddi_adj'], emb_dim=64, device=DEVICE, ddi_in_memory=True).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location='cpu'))
    model.eval()
    def fn(seq):
        out = model(seq)
        return out[0] if isinstance(out, tuple) else out
    preds = eval_standard(fn, data if data is not None else base['eval'], base['voc_size'], tuple_out=False)
    m, mv = evaluate(preds, base)
    return m, mv

def run_safedrug(base, ckpt, seed, aka=False, data=None):
    from models import SafeDrugModel, AKASafeMedModel
    from util import buildMPNN
    MPNNSet, N_fp, avg_proj = buildMPNN(base['molecule'], base['voc']['med_voc'].idx2word, 2, DEVICE)
    cls = AKASafeMedModel if aka else SafeDrugModel
    model = cls(base['voc_size'], base['ddi_adj'], base['ddi_mask_H'], MPNNSet, N_fp, avg_proj, emb_dim=64, device=DEVICE).to(DEVICE)
    sd = torch.load(ckpt, map_location='cpu')
    if 'model' in sd and isinstance(sd, dict) and not any(k.startswith('embeddings') for k in sd):
        sd = sd['model']
    model.load_state_dict(sd)
    model.eval()
    def fn(seq):
        return model(seq)
    preds = eval_standard(fn, data if data is not None else base['eval'], base['voc_size'], tuple_out=True)
    m, mv = evaluate(preds, base)
    return m, mv

def run_retain(base, ckpt, seed, threshold=0.4, data=None):
    from models import Retain
    model = Retain(base['voc_size'], device=DEVICE).to(DEVICE)
    ck = torch.load(ckpt, map_location='cpu')
    model.load_state_dict(ck['model'] if isinstance(ck, dict) and 'model' in ck else ck)
    model.eval()
    preds = []
    for patient in (data if data is not None else base['eval']):
        if len(patient) < 2:
            continue
        pat = []
        for i in range(1, len(patient)):
            adm = patient[i]
            y = np.zeros(base['voc_size'][2], dtype=np.float32); y[adm[2]] = 1
            with torch.no_grad():
                logits = model(patient[:i]).detach().cpu().numpy()[0]
            prob = sigmoid_np(logits)
            pred = (prob >= threshold).astype(np.float32)
            pat.append((y, pred, prob))
        preds.append(pat)
    m, mv = evaluate(preds, base)
    return m, mv

def run_micron(base, ckpt, seed, data=None):
    from models import MICRON
    model = MICRON(base['voc_size'], base['ddi_adj'], emb_dim=64, device=DEVICE).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location='cpu'))
    model.eval()
    preds = []
    for patient in (data if data is not None else base['eval']):
        if len(patient) < 2:
            continue
        pat = []
        representation_base = None
        y_old = None
        for adm_idx in range(len(patient)):
            adm = patient[adm_idx]
            y = np.zeros(base['voc_size'][2], dtype=np.float32); y[adm[2]] = 1
            with torch.no_grad():
                if adm_idx == 0:
                    representation_base, _, _, _, _ = model(patient[:1])
                    logits = representation_base
                else:
                    _, _, residual, _, _ = model(patient[:adm_idx + 1])
                    representation_base = representation_base + residual
                    logits = representation_base
            prob = sigmoid_np(logits.detach().cpu().numpy()[0])
            if adm_idx == 0:
                pred = np.zeros(base['voc_size'][2], dtype=np.float32)
                pred[prob >= 0.8] = 1
                pred[prob < 0.2] = 0
                # official MICRON code initializes the previous prescription with visit-0 ground truth
                y_old = np.zeros(base['voc_size'][2], dtype=np.float32)
                y_old[adm[2]] = 1
            else:
                pred = (y_old == 1).astype(np.float32)
                pred[prob >= 0.8] = 1
                pred[prob < 0.2] = 0
                y_old = pred.copy()
            pat.append((y, pred, prob))
        preds.append(pat)
    m, mv = evaluate(preds, base)
    return m, mv


def run_cognet(base, ckpt, seed, data=None):
    from types import SimpleNamespace
    from torch.utils.data import DataLoader
    from COGNet_model import COGNet
    from data_loader import mimic_data, pad_batch_v2_eval
    from recommend import eval_recommend_batch
    from util import output_flatten, sequence_output_process
    args = SimpleNamespace(max_len=45, beam_size=4, datadir=DATA, batch_size=1)
    voc_size = base['voc_size']
    END_TOKEN = voc_size[2] + 1
    DIAG_PAD_TOKEN = voc_size[0] + 2
    PROC_PAD_TOKEN = voc_size[1] + 2
    MED_PAD_TOKEN = voc_size[2] + 2
    SOS_TOKEN = voc_size[2]
    TOKENS = [END_TOKEN, DIAG_PAD_TOKEN, PROC_PAD_TOKEN, MED_PAD_TOKEN, SOS_TOKEN]
    model = COGNet(voc_size, base['ehr_adj'], base['ddi_adj'], base['ddi_mask_H'], emb_dim=64, device=DEVICE).to(DEVICE)
    sd = torch.load(ckpt, map_location='cpu')
    if 'model' in sd and isinstance(sd, dict) and not any(k.startswith('diag_embedding') for k in sd):
        sd = sd['model']
    model.load_state_dict(sd)
    model.eval()
    ds = mimic_data(data if data is not None else base['eval'])
    dl = DataLoader(ds, batch_size=1, collate_fn=pad_batch_v2_eval, shuffle=False, pin_memory=True)
    preds = []
    for idx, data in enumerate(dl):
        (diseases, procedures, medications, seq_length, d_length_matrix, p_length_matrix, m_length_matrix,
         d_mask_matrix, p_mask_matrix, m_mask_matrix, dec_disease, stay_disease, dec_disease_mask,
         stay_disease_mask, dec_proc, stay_proc, dec_proc_mask, stay_proc_mask) = data
        output_logits = eval_recommend_batch(model, data, DEVICE, TOKENS, args)
        labels, predictions = output_flatten(medications, output_logits, seq_length, m_length_matrix, voc_size[2],
                                             END_TOKEN, DEVICE, training=False, testing=False, max_len=args.max_len)
        pat = []
        for label, prediction in zip(labels, predictions):
            y = np.zeros(voc_size[2], dtype=np.float32); y[label] = 1
            out_list, sorted_predict = sequence_output_process(prediction, [voc_size[2], voc_size[2] + 1])
            prob = np.mean(prediction[:, :-2], axis=0)
            pred = np.zeros(voc_size[2], dtype=np.float32); pred[out_list] = 1
            pat.append((y, pred, prob))
        preds.append(pat)
    m, mv = evaluate(preds, base)
    return m, mv

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    base = load_base()
    t0 = time.time()
    if args.model == 'GAMENet':
        m, mv = run_gamenet(base, args.ckpt, args.seed)
    elif args.model == 'SafeDrug':
        m, mv = run_safedrug(base, args.ckpt, args.seed, aka=False)
    elif args.model == 'AKA-SafeMed':
        m, mv = run_safedrug(base, args.ckpt, args.seed, aka=True)
    elif args.model == 'RETAIN':
        m, mv = run_retain(base, args.ckpt, args.seed)
    elif args.model == 'MICRON':
        m, mv = run_micron(base, args.ckpt, args.seed)
    elif args.model == 'COGNet':
        m, mv = run_cognet(base, args.ckpt, args.seed)
    else:
        raise ValueError(args.model)
    print(json.dumps({'model': args.model, 'seed': args.seed, 'tag': args.tag, 'patient': m, 'visit': mv, 'sec': round(time.time() - t0, 1)}))
