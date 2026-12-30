# -*- coding: utf-8 -*-
"""Zero-shot evaluation of MIMIC-IV-trained MDGNet-CAP on mapped MIMIC-III."""
import os, sys, json, glob, pickle, argparse
import numpy as np
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC); sys.path.insert(0, SRC)
ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'
os.environ['MDGNET_DATA_DIR'] = os.path.join(ROOT, 'MDGNet_release', 'data', 'mimic-iii-mapped')
from exp_emb_dim import load_data
from eval_mdgnet_p4_cal import evaluate
from stage0_utils import quiet_extract
from eval_improve import build_model

S = os.path.join(ROOT, 'MDGNet_release', 'saved', 'improve')
OUT = os.path.join(ROOT, 'outputs', 'mdgnet_runs', 'external')
os.makedirs(OUT, exist_ok=True)
KEYS = ['jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med']
DEV = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def avg_state(run_dir, eps):
    states = []
    for e in eps:
        fs = glob.glob(os.path.join(run_dir, f'Epoch_{e}_*.model'))
        assert len(fs) == 1, (run_dir, e, fs)
        states.append(torch.load(fs[0], map_location='cpu'))
    out = {k: sum(s[k].float() for s in states) / len(states) for k in states[0] if states[0][k].is_floating_point()}
    for k in states[0]:
        if not states[0][k].is_floating_point():
            out[k] = states[0][k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='727,2023,3407')
    ap.add_argument('--split', default='data_eval', choices=['data_eval', 'data_test'])
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(',')]
    bundle = load_data()
    pats = bundle[args.split]
    print('mimic-iii', args.split, 'patients', len(pats), 'visits', sum(len(p) for p in pats), flush=True)
    cfg = {'variant': 'attn', 'dim': 256, 'use_prev_copy': True, 'copy_mode': 'scalar'}
    model = build_model(bundle, cfg).to(DEV)
    model.eval()
    res = {'split': args.split, 'n_patients': len(pats), 'n_visits': sum(len(p) for p in pats), 'seeds': {}}
    logits_all, gt, lens = [], None, None
    for s in seeds:
        rd = os.path.join(S, f'de_s{s}')
        ev = json.load(open(os.path.join(rd, 'clean_eval.json'), encoding='utf-8'))
        model.load_state_dict(avg_state(rd, ev['swa_epochs']))
        lg, g, ln = quiet_extract(model, pats)
        gt, lens = g, ln
        m0 = evaluate(lg, g, ln, 0.5, 0.0)
        m5 = evaluate(lg, g, ln, 0.5, 0.05)
        res['seeds'][str(s)] = {'swa_epochs': ev['swa_epochs'],
                                'test_lam0': {k: float(m0[k]) for k in KEYS},
                                'test_lam005': {k: float(m5[k]) for k in KEYS}}
        print('seed', s, 'lam0', {k: round(float(m0[k]), 4) for k in KEYS}, flush=True)
        logits_all.append(lg)
    ens = np.mean(np.stack(logits_all, 0), axis=0)
    for lam in (0.0, 0.025, 0.05):
        m = evaluate(ens, gt, lens, 0.5, lam)
        key = 'ensemble_lam0' if lam == 0 else f'ensemble_lam{lam}'
        res[key] = {k: float(m[k]) for k in KEYS}
        print('ensemble lam', lam, {k: round(float(m[k]), 4) for k in KEYS}, flush=True)
    arr = np.array([[res['seeds'][str(s)]['test_lam0'][k] for k in KEYS] for s in seeds])
    res['single_mean_std_lam0'] = {k: [float(arr[:, i].mean()), float(arr[:, i].std(ddof=1))] for i, k in enumerate(KEYS)}
    json.dump(res, open(os.path.join(OUT, 'mimic3_zeroshot.json'), 'w', encoding='utf-8'), indent=1)
    print('saved', os.path.join(OUT, 'mimic3_zeroshot.json'))


if __name__ == '__main__':
    main()
