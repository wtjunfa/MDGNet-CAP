# -*- coding: utf-8 -*-
"""Evaluate one 5-fold CV run (SWA top-3 by val JA, lambda on val, test on held-out fold)."""
import os, sys, json, glob, re, argparse
import numpy as np
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC); sys.path.insert(0, SRC)
ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'
from exp_emb_dim import load_data
from eval_mdgnet_p4_cal import evaluate
from stage0_utils import quiet_extract
from eval_improve import build_model

LAMS = [round(0.025 * i, 3) for i in range(17)]
KEYS = ['jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med']
DEV = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def avg_state(files):
    states = [torch.load(f, map_location='cpu') for f in files]
    out = {k: sum(s[k].float() for s in states) / len(states) for k in states[0] if states[0][k].is_floating_point()}
    for k in states[0]:
        if not states[0][k].is_floating_point():
            out[k] = states[0][k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    args = ap.parse_args()
    run_dir = os.path.abspath(args.run_dir)
    result = json.load(open(os.path.join(run_dir, 'test_metrics.json'), encoding='utf-8'))
    cfg = dict(result.get('config', result))
    cfg['variant'] = result.get('variant'); cfg['dim'] = result.get('dim'); cfg['seed'] = result.get('seed')
    cfg['use_prev_copy'] = result.get('use_prev_copy', False)
    cfg['copy_mode'] = result.get('copy_mode', 'scalar') or 'scalar'
    bundle = load_data()
    val_pats = bundle['data_eval']; test_pats = bundle['data_test']
    model = build_model(bundle, cfg).to(DEV)
    eps = {}
    for f in glob.glob(os.path.join(run_dir, 'Epoch_*.model')):
        m = re.match(r'Epoch_(\d+)_TARGET_[0-9.]+_JA_([0-9.]+)_DDI_([0-9.]+)\.model', os.path.basename(f))
        if m:
            eps[int(m.group(1))] = (f, float(m.group(2)))
    if not eps:
        print('no checkpoints', run_dir); return
    top = sorted(eps, key=lambda e: (eps[e][1], e), reverse=True)[:3]
    model.load_state_dict(avg_state([eps[e][0] for e in top])); model.eval()
    lv, gtv, lnv = quiet_extract(model, val_pats)
    lt, gtt, lnt = quiet_extract(model, test_pats)
    best = None
    for lam in LAMS:
        mv = evaluate(lv, gtv, lnv, 0.5, lam)
        if mv['ddi_rate'] <= 0.06 and (best is None or mv['jaccard'] > best[1]['jaccard']):
            best = (lam, mv)
    if best is None:
        best = (0.0, evaluate(lv, gtv, lnv, 0.5, 0.0))
    lam, mv = best
    mt = evaluate(lt, gtt, lnt, 0.5, lam)
    out = {'run_dir': run_dir, 'swa_epochs': sorted(top), 'lam': lam,
           'val': {k: float(mv[k]) for k in KEYS}, 'test': {k: float(mt[k]) for k in KEYS},
           'n_train': result.get('train_size'), 'n_val': result.get('eval_size'), 'n_test': result.get('test_size')}
    json.dump(out, open(os.path.join(run_dir, 'cv_eval.json'), 'w', encoding='utf-8'), indent=1)
    print('[cv]', os.path.basename(run_dir), 'eps', out['swa_epochs'], 'lam', lam,
          'val JA %.4f | test' % mv['jaccard'], {k: round(float(mt[k]), 4) for k in KEYS}, flush=True)


if __name__ == '__main__':
    main()
