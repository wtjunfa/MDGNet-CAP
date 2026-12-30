# -*- coding: utf-8 -*-
"""Evaluate a training run of train_mdgnet_p4.py under the clean protocol.

Reads <run_dir>/test_metrics.json (config), evaluates best checkpoint and SWA
(top-3 saved checkpoints by clean-val Jaccard) on the clean val/test sets,
selects lambda on clean val (DDI<=0.06) and writes <run_dir>/clean_eval.json.
"""
import os, sys, json, glob, re, pickle, argparse
import numpy as np
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC)
sys.path.insert(0, SRC)

from clean_protocol import save_split, clean_patients
from exp_emb_dim import load_data
from eval_mdgnet_p4_cal import evaluate
from models_p4 import MDGNetP4
from stage0_utils import quiet_extract

ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'
DEV = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
LAMS = [round(0.025 * i, 3) for i in range(17)]


def build_model(bundle, cfg):
    v = cfg['variant']
    dim = int(cfg['dim'])
    prev = bool(cfg.get('use_prev_copy', False))
    cmode = cfg.get('copy_mode', 'scalar') or 'scalar'
    flags = {'attn': (True, False, False), 'p4': (True, True, True), 'inter': (False, True, False),
             'set': (False, False, True), 'base': (False, False, False)}
    ap, ih, se = flags[v]
    return MDGNetP4(
        bundle['voc_size'], bundle['ehr_adj'], bundle['ddi_adj'], bundle['ddi_mask_H'],
        bundle['MPNNSet'], bundle['N_fingerprint'], bundle['average_projection'],
        emb_dim=dim, device=DEV, use_llm=False, use_transformer=False,
        use_mpnn=True, use_med_history=True, use_mol_agg=False, use_ddi_personal=False,
        use_set_gen=True, use_attn_pool=ap, use_interact_head=ih, use_set_enc=se,
        use_prev_copy=prev,
        copy_mode=cmode,
    ).to(DEV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    args = ap.parse_args()
    run_dir = os.path.abspath(args.run_dir)
    res_file = os.path.join(run_dir, 'test_metrics.json')
    result = json.load(open(res_file, encoding='utf-8'))
    cfg = result.get('config', result)
    cfg.setdefault('variant', result.get('variant'))
    cfg.setdefault('dim', result.get('dim'))
    cfg.setdefault('seed', result.get('seed'))
    cfg['use_prev_copy'] = result.get('use_prev_copy', cfg.get('use_prev_copy', False))
    cfg['copy_mode'] = result.get('copy_mode', cfg.get('copy_mode', 'scalar'))

    bundle = load_data()
    val_mask, test_mask = save_split(bundle)
    val_pats = clean_patients(bundle['data_test'], val_mask)
    test_pats = clean_patients(bundle['data_eval'], test_mask)

    model = build_model(bundle, cfg)
    # saved epochs (only improving epochs are saved)
    eps = {}
    for f in glob.glob(os.path.join(run_dir, 'Epoch_*.model')):
        m = re.match(r'Epoch_(\d+)_TARGET_[0-9.]+_JA_([0-9.]+)_DDI_([0-9.]+)\.model', os.path.basename(f))
        if m:
            eps[int(m.group(1))] = (f, float(m.group(2)))
    out = {'run_dir': run_dir, 'config': {k: cfg.get(k) for k in ['variant', 'seed', 'dim', 'epochs', 'use_prev_copy', 'weight_decay', 'clean_val']},
           'result_test_best': result.get('test_metrics'), 'result_best_epoch': result.get('best_epoch')}
    if not eps:
        print('[eval_improve] no epoch checkpoints in', run_dir)
        json.dump(out, open(os.path.join(run_dir, 'clean_eval.json'), 'w', encoding='utf-8'), indent=1)
        return

    def eval_state(state, tag):
        model.load_state_dict(state); model.eval()
        lv, gtv, lnv = quiet_extract(model, val_pats)
        lt, gtt, lnt = quiet_extract(model, test_pats)
        rows = []
        for lam in LAMS:
            m = evaluate(lv, gtv, lnv, 0.5, lam)
            rows.append({'lam': lam, **{k: float(v) for k, v in m.items()}})
        best = None
        for r in rows:
            if r['ddi_rate'] <= 0.06 and (best is None or r['jaccard'] > best['jaccard']):
                best = r
        if best is None:
            best = min(rows, key=lambda r: r['ddi_rate'])
        mt0 = evaluate(lt, gtt, lnt, 0.5, 0.0)
        mt = evaluate(lt, gtt, lnt, 0.5, best['lam'])
        return {'val_selected': best, 'test_lam0': {k: float(v) for k, v in mt0.items()},
                'test_cal': {k: float(v) for k, v in mt.items()},
                'logits_val': lv, 'gt_val': gtv, 'lens_val': lnv,
                'logits_test': lt, 'gt_test': gtt, 'lens_test': lnt}

    # best epoch
    best_ep = max(eps, key=lambda e: (eps[e][1], e))
    sd_best = torch.load(eps[best_ep][0], map_location='cpu')
    out['best_epoch'] = best_ep
    rb = eval_state(sd_best, 'best')
    out['best'] = {k: rb[k] for k in ['val_selected', 'test_lam0', 'test_cal']}
    pickle.dump({'logits_val': rb['logits_val'], 'gt_val': rb['gt_val'], 'lens_val': rb['lens_val'],
                 'logits_test': rb['logits_test'], 'gt_test': rb['gt_test'], 'lens_test': rb['lens_test'],
                 'epochs': [best_ep]}, open(os.path.join(run_dir, 'best_clean.pkl'), 'wb'))

    # SWA top-3 saved epochs by clean-val JA
    top = sorted(eps, key=lambda e: (eps[e][1], e), reverse=True)[:3]
    states = [torch.load(eps[e][0], map_location='cpu') for e in top]
    avg = {k: sum(s[k].float() for s in states) / len(states) for k in states[0].keys()}
    out['swa_epochs'] = sorted(top)
    rs = eval_state(avg, 'swa')
    out['swa'] = {k: rs[k] for k in ['val_selected', 'test_lam0', 'test_cal']}
    pickle.dump({'logits_val': rs['logits_val'], 'gt_val': rs['gt_val'], 'lens_val': rs['lens_val'],
                 'logits_test': rs['logits_test'], 'gt_test': rs['gt_test'], 'lens_test': rs['lens_test'],
                 'epochs': sorted(top), 'lam': rs['val_selected']['lam']},
                open(os.path.join(run_dir, 'swa_clean.pkl'), 'wb'))
    json.dump(out, open(os.path.join(run_dir, 'clean_eval.json'), 'w', encoding='utf-8'), indent=1)
    print('[eval_improve]', os.path.basename(run_dir),
          'best ep', best_ep, 'test JA %.4f DDI %.4f' % (rb['test_cal']['jaccard'], rb['test_cal']['ddi_rate']),
          '| SWA', out['swa_epochs'], 'lam', rs['val_selected']['lam'],
          'test JA %.4f F1 %.4f PRAUC %.4f DDI %.4f' % (rs['test_cal']['jaccard'], rs['test_cal']['avg_f1'],
                                                         rs['test_cal']['prauc'], rs['test_cal']['ddi_rate']),
          flush=True)


if __name__ == '__main__':
    main()
