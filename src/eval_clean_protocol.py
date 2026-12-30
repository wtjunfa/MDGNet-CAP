# -*- coding: utf-8 -*-
"""Clean (deduplicated) evaluation of the MDGNet family.

Protocol (see clean_protocol.py):
  train = data[:6024] (6,024 unique patients, identical to the original split)
  val   = 506 unseen patients of data_test
  test  = 506 unseen patients of data_eval

For each variant and seed:
  * evaluate every saved checkpoint on the clean validation set (tau=0.5, lam=0)
  * SWA = equal-weight average of the top-3 saved checkpoints (epoch>=20) by clean-val Jaccard
  * calibration coefficient lambda is selected on clean val (max Jaccard with DDI<=0.06)
  * clean-test metrics are reported at lambda=0 and lambda=lambda*
  * best checkpoint (max clean-val Jaccard) is evaluated on clean val/test as well
Ensemble (3 seeds, logit average) is computed for the 'attn' variant.
"""
import os, sys, glob, json, pickle, argparse, time, re
import numpy as np
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC)
sys.path.insert(0, SRC)

from clean_protocol import save_split, load_split, clean_patients, OUT as CLEAN_OUT
from exp_emb_dim import load_data
from extract_logits import build_base
from eval_mdgnet_p4_cal import build_p4, ckpt_path_for_epoch, evaluate
from models_p4 import MDGNetP4

DEV = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'
P4_DIR = os.path.join(ROOT, 'MDGNet_release', 'saved', 'MDGNet_P4')
BASE_DIR = os.path.join(SRC, 'saved')
LAM_GRID = [round(0.025 * i, 3) for i in range(17)]  # 0 .. 0.40 step 0.025
SEEDS = [727, 2023, 3407]
DDI_CAP = 0.06


def quiet_extract(model, patients):
    logits_list, gts, lens = [], [], []
    with torch.no_grad():
        for patient in patients:
            lens.append(len(patient))
            for adm_idx, adm in enumerate(patient):
                out = model(patient[:adm_idx + 1])
                if isinstance(out, tuple):
                    out = out[0]
                logits_list.append(out.squeeze(0).detach().cpu().numpy().astype(np.float32))
                gts.append(list(map(int, adm[2])))
    return np.stack(logits_list), gts, lens


def saved_epochs(d):
    out = []
    for f in glob.glob(os.path.join(d, 'Epoch_*.model')):
        m = re.match(r'Epoch_(\d+)_', os.path.basename(f))
        if m:
            out.append(int(m.group(1)))
    return sorted(set(out))


def build_model(bundle, variant):
    if variant == 'base':
        m = build_base(bundle)
    else:
        m = build_p4(bundle, variant)
    return m.to(DEV)


def run_variant_seed(bundle, val_pats, test_pats, variant, seed, cache, min_epoch=0):
    d = os.path.join(BASE_DIR, f'MDGNet_512_sg_full_s{seed}') if variant == 'base' else os.path.join(P4_DIR, f'{variant}_s{seed}')
    eps = [e for e in saved_epochs(d) if e >= min_epoch]
    model = build_model(bundle, variant)
    ep_metrics = cache.get('epochs', {})
    for e in eps:
        if str(e) in ep_metrics:
            continue
        t0 = time.time()
        sd = torch.load(ckpt_path_for_epoch(d, e), map_location='cpu')
        model.load_state_dict(sd)
        model.eval()
        lg, gt, lens = quiet_extract(model, val_pats)
        m = evaluate(lg, gt, lens, 0.5, 0.0)
        ep_metrics[str(e)] = {k: float(v) for k, v in m.items()}
        cache['epochs'] = ep_metrics
        print(f'[{variant} s{seed}] ep{e} val JA={m["jaccard"]:.4f} DDI={m["ddi_rate"]:.4f} ({time.time()-t0:.1f}s)', flush=True)
        with open(os.path.join(CLEAN_OUT, f'epochs_{variant}_s{seed}.json'), 'w', encoding='utf-8') as fh:
            json.dump(ep_metrics, fh, indent=1)
    cache['epochs'] = ep_metrics
    return eps, ep_metrics


def eval_lam_sweep(logits, gt, lens):
    rows = []
    for lam in LAM_GRID:
        m = evaluate(logits, gt, lens, 0.5, lam)
        rows.append({'lam': lam, **{k: float(v) for k, v in m.items()}})
    best = None
    for r in rows:
        if r['ddi_rate'] <= DDI_CAP:
            if best is None or r['jaccard'] > best['jaccard']:
                best = r
    if best is None:
        best = min(rows, key=lambda r: r['ddi_rate'])
    return rows, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', required=True)
    ap.add_argument('--seeds', default='727,2023,3407')
    ap.add_argument('--min_epoch', type=int, default=0)
    args = ap.parse_args()
    variants = args.variants.split(',')
    seeds = [int(x) for x in args.seeds.split(',')]

    bundle = load_data()
    val_mask, test_mask = save_split(bundle)
    val_pats = clean_patients(bundle['data_test'], val_mask)
    test_pats = clean_patients(bundle['data_eval'], test_mask)
    print(f'clean val {len(val_pats)} patients / {sum(len(p) for p in val_pats)} visits; '
          f'clean test {len(test_pats)} / {sum(len(p) for p in test_pats)}', flush=True)

    for variant in variants:
        res_path = os.path.join(CLEAN_OUT, f'clean_{variant}.json')
        if os.path.exists(res_path):
            res = json.load(open(res_path, encoding='utf-8'))
        else:
            res = {'variant': variant, 'seeds': {}, 'swa': {}, 'best': {}, 'ensemble': {}}
        for seed in seeds:
            if str(seed) in res['seeds'] and res['seeds'][str(seed)].get('done'):
                print(f'[{variant} s{seed}] done, skip', flush=True)
                continue
            cache_path = os.path.join(CLEAN_OUT, f'epochs_{variant}_s{seed}.json')
            cache = {'epochs': json.load(open(cache_path, encoding='utf-8'))} if os.path.exists(cache_path) else {}
            eps, ep_metrics = run_variant_seed(bundle, val_pats, test_pats, variant, seed, cache, args.min_epoch)
            ranked = sorted(eps, key=lambda e: (ep_metrics[str(e)]['jaccard'], e), reverse=True)
            swa_eps = sorted(ranked[:3])
            late = [e for e in eps if e >= 20]
            swa_late = sorted(sorted(late, key=lambda e: (ep_metrics[str(e)]['jaccard'], e), reverse=True)[:3]) if late else []
            # SWA state
            states = [torch.load(ckpt_path_for_epoch(d_path(variant, seed), e), map_location='cpu') for e in swa_eps]
            avg = {k: sum(sd[k].float() for sd in states) / len(states) for k in states[0].keys()}
            model = build_model(bundle, variant)
            model.load_state_dict(avg)
            model.eval()
            lg_v, gt_v, lens_v = quiet_extract(model, val_pats)
            lg_t, gt_t, lens_t = quiet_extract(model, test_pats)
            rows_val, best_val = eval_lam_sweep(lg_v, gt_v, lens_v)
            lam_star = best_val['lam']
            m_test_lam0 = evaluate(lg_t, gt_t, lens_t, 0.5, 0.0)
            m_test_cal = evaluate(lg_t, gt_t, lens_t, 0.5, lam_star)
            with open(os.path.join(CLEAN_OUT, f'swa_{variant}_s{seed}.pkl'), 'wb') as fh:
                pickle.dump({'logits_val': lg_v, 'gt_val': gt_v, 'lens_val': lens_v,
                             'logits_test': lg_t, 'gt_test': gt_t, 'lens_test': lens_t,
                             'swa_epochs': swa_eps, 'lam_star': lam_star}, fh)
            res['seeds'][str(seed)] = {
                'swa_epochs': swa_eps,
                'val_sweep': rows_val,
                'val_selected': best_val,
                'lam_star': lam_star,
                'test_lam0': {k: float(v) for k, v in m_test_lam0.items()},
                'test_cal': {k: float(v) for k, v in m_test_cal.items()},
                'done': True,
            }
            print(f'[{variant} s{seed}] SWA eps {swa_eps} lam*={lam_star} | val JA={best_val["jaccard"]:.4f} '
                  f'DDI={best_val["ddi_rate"]:.4f} | test lam0 JA={m_test_lam0["jaccard"]:.4f} '
                  f'cal JA={m_test_cal["jaccard"]:.4f} DDI={m_test_cal["ddi_rate"]:.4f}', flush=True)
            if swa_late and swa_late != swa_eps:
                states_l = [torch.load(ckpt_path_for_epoch(d_path(variant, seed), e), map_location='cpu') for e in swa_late]
                avg_l = {k: sum(sd[k].float() for sd in states_l) / len(states_l) for k in states_l[0].keys()}
                model.load_state_dict(avg_l)
                model.eval()
                lg_vl, gt_vl, lens_vl = quiet_extract(model, val_pats)
                lg_tl, gt_tl, lens_tl = quiet_extract(model, test_pats)
                m_vl = evaluate(lg_vl, gt_vl, lens_vl, 0.5, 0.0)
                m_tl = evaluate(lg_tl, gt_tl, lens_tl, 0.5, 0.0)
                res['seeds'][str(seed)]['swa_late'] = {'epochs': swa_late,
                                                       'val_lam0': {k: float(v) for k, v in m_vl.items()},
                                                       'test_lam0': {k: float(v) for k, v in m_tl.items()}}
                print(f'[{variant} s{seed}] late-SWA eps {swa_late} val JA={m_vl["jaccard"]:.4f} test JA={m_tl["jaccard"]:.4f}', flush=True)
            # best checkpoint on clean val
            best_ep = max(eps, key=lambda e: (ep_metrics[str(e)]['jaccard'], e))
            sd = torch.load(ckpt_path_for_epoch(d_path(variant, seed), best_ep), map_location='cpu')
            model.load_state_dict(sd)
            model.eval()
            lg_vb, gt_vb, lens_vb = quiet_extract(model, val_pats)
            lg_tb, gt_tb, lens_tb = quiet_extract(model, test_pats)
            m_best_val = evaluate(lg_vb, gt_vb, lens_vb, 0.5, 0.0)
            m_best_test = evaluate(lg_tb, gt_tb, lens_tb, 0.5, 0.0)
            with open(os.path.join(CLEAN_OUT, f'best_{variant}_s{seed}.pkl'), 'wb') as fh:
                pickle.dump({'logits_val': lg_vb, 'gt_val': gt_vb, 'lens_val': lens_vb,
                             'logits_test': lg_tb, 'gt_test': gt_tb, 'lens_test': lens_tb,
                             'best_epoch': best_ep}, fh)
            res['best'][str(seed)] = {'best_epoch': best_ep,
                                      'val': {k: float(v) for k, v in m_best_val.items()},
                                      'test': {k: float(v) for k, v in m_best_test.items()}}
            print(f'[{variant} s{seed}] best ep {best_ep} val JA={m_best_val["jaccard"]:.4f} test JA={m_best_test["jaccard"]:.4f}', flush=True)
            with open(res_path, 'w', encoding='utf-8') as fh:
                json.dump(res, fh, ensure_ascii=False, indent=1)

        # ensemble for attn when all seeds available
        if variant == 'attn' and all(str(s) in res['seeds'] and res['seeds'][str(s)].get('done') for s in SEEDS):
            if not res.get('ensemble'):
                pkls = [pickle.load(open(os.path.join(CLEAN_OUT, f'swa_attn_s{s}.pkl'), 'rb')) for s in SEEDS]
                ens_v = np.mean(np.stack([p['logits_val'] for p in pkls], 0), axis=0)
                ens_t = np.mean(np.stack([p['logits_test'] for p in pkls], 0), axis=0)
                rows_val, best_val = eval_lam_sweep(ens_v, pkls[0]['gt_val'], pkls[0]['lens_val'])
                lam_star = best_val['lam']
                m0 = evaluate(ens_t, pkls[0]['gt_test'], pkls[0]['lens_test'], 0.5, 0.0)
                mc = evaluate(ens_t, pkls[0]['gt_test'], pkls[0]['lens_test'], 0.5, lam_star)
                res['ensemble'] = {
                    'val_sweep': rows_val, 'val_selected': best_val, 'lam_star': lam_star,
                    'test_lam0': {k: float(v) for k, v in m0.items()},
                    'test_cal': {k: float(v) for k, v in mc.items()},
                }
                print(f'[attn ensemble] lam*={lam_star} val JA={best_val["jaccard"]:.4f} | '
                      f'test lam0 JA={m0["jaccard"]:.4f} cal JA={mc["jaccard"]:.4f} DDI={mc["ddi_rate"]:.4f}', flush=True)
        with open(res_path, 'w', encoding='utf-8') as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
        print(f'[{variant}] saved {res_path}', flush=True)


def d_path(variant, seed):
    return os.path.join(BASE_DIR, f'MDGNet_512_sg_full_s{seed}') if variant == 'base' else os.path.join(P4_DIR, f'{variant}_s{seed}')


if __name__ == '__main__':
    main()
