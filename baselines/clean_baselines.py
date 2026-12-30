# -*- coding: utf-8 -*-
"""Evaluate baseline models on the clean (deduplicated) test/validation subsets.

  clean val  = 506 unseen patients of data_test  (original test split)
  clean test = 506 unseen patients of data_eval  (original eval split)
"""
import os, sys, json, glob, re, time, argparse
import numpy as np
import torch
import dill

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
from unified_eval import load_base, evaluate, DEVICE, OUT, DATA
import run_unified_baselines as rub

ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'
CLEAN_OUT = os.path.join(ROOT, 'outputs', 'mdgnet_runs', 'clean_protocol')
DESK = r'C:/Users/JUNFA/Desktop/LLMDGTN_重新跑数据/baselines'
SAVED = os.path.join(DESK, 'baselines', 'saved')
DNMDR_SAVED = os.path.join(DESK, 'dnmdr', 'saved')
WS_SAVED = os.path.join(HERE, 'saved')


def sig(p):
    return tuple((tuple(sorted(v[0])), tuple(sorted(v[1])), tuple(sorted(v[2]))) for v in p)


def clean_sets(base):
    tr = set(sig(p) for p in base['train'])
    val = [p for p in base['test'] if sig(p) not in tr]
    test = [p for p in base['eval'] if sig(p) not in tr]
    return val, test


def run_lr_ecc(base, which, data):
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.multioutput import ClassifierChain
    voc = base['voc']
    diag_voc, pro_voc, med_voc = voc['diag_voc'], voc['pro_voc'], voc['med_voc']

    def cd(patients):
        i1 = len(diag_voc.idx2word); i2 = len(pro_voc.idx2word); ol = len(med_voc.idx2word)
        X, y = [], []
        for p in patients:
            for v in p:
                x = np.zeros(i1 + i2); x[v[0]] = 1; x[np.array(v[1]) + i1] = 1
                o = np.zeros(ol); o[v[2]] = 1
                X.append(x); y.append(o)
        return np.array(X), np.array(y)

    train_X, train_y = cd(base['train'])
    eval_X, eval_y = cd(data)
    if which == 'LR':
        clf = OneVsRestClassifier(LogisticRegression())
        clf.fit(train_X, train_y)
        prob = clf.predict_proba(eval_X); pred = clf.predict(eval_X)
    else:
        col_sum = train_y.sum(axis=0)
        valid = np.where((col_sum > 0) & (col_sum < len(train_y)))[0]
        clf = ClassifierChain(LogisticRegression(max_iter=1000))
        clf.fit(train_X, train_y[:, valid])
        pv = clf.predict_proba(eval_X); dv = clf.predict(eval_X)
        prob = np.zeros_like(eval_y); prob[:, valid] = pv
        pred = np.zeros_like(eval_y); pred[:, valid] = dv
    prob = prob.astype(np.float32); pred = pred.astype(np.float32)
    preds, idx = [], 0
    for p in data:
        pat = []
        for v in p:
            pat.append((eval_y[idx].astype(np.float32), pred[idx], prob[idx])); idx += 1
        preds.append(pat)
    return evaluate(preds, base)


def best_file(d):
    fs = glob.glob(os.path.join(d, '*.model'))
    def sc(f):
        m = re.search(r'JA_([0-9.]+)', os.path.basename(f))
        return float(m.group(1)) if m else -1.0
    return max(fs, key=sc)


def epochs_in(d):
    eps = {}
    for f in glob.glob(os.path.join(d, 'Epoch_*.model')):
        m = re.match(r'Epoch_(\d+)_', os.path.basename(f))
        if m:
            eps[int(m.group(1))] = f
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True)
    ap.add_argument('--seeds', default='727,2023,3407')
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(',')]
    base = load_base()
    val, test = clean_sets(base)
    print('clean val', len(val), 'clean test', len(test), flush=True)

    if args.task in ('LR', 'ECC'):
        out = os.path.join(CLEAN_OUT, f'baseline_{args.task}.json')
        t0 = time.time()
        m, mv = run_lr_ecc(base, args.task, test)
        rec = {'model': args.task, 'seed': 0, 'patient': m, 'visit': mv, 'sec': round(time.time() - t0, 1)}
        json.dump(rec, open(out, 'w', encoding='utf-8'), indent=1)
        print(args.task, {k: round(v, 4) for k, v in m.items()}, flush=True)
        return

    if args.task == 'GAMENet':
        for s in seeds:
            out = os.path.join(CLEAN_OUT, f'baseline_GAMENet_{s}.json')
            if os.path.exists(out):
                continue
            ck = os.path.join(WS_SAVED, f'GAMENet_s{s}', 'best.model')
            if not os.path.exists(ck):
                ck = os.path.join(SAVED, f'GAMENet_s{s}', 'best.model')
            if not os.path.exists(ck):
                print('missing ckpt', ck, flush=True); continue
            m, mv = rub.run_gamenet(base, ck, s, data=test)
            json.dump({'model': 'GAMENet', 'seed': s, 'ckpt': ck, 'patient': m, 'visit': mv},
                      open(out, 'w', encoding='utf-8'), indent=1)
            print('GAMENet', s, {k: round(v, 4) for k, v in m.items()}, flush=True)
    elif args.task == 'AKA-SafeMed':
        for s in seeds:
            out = os.path.join(CLEAN_OUT, f'baseline_AKA-SafeMed_{s}.json')
            if os.path.exists(out):
                continue
            ck = os.path.join(WS_SAVED, f'AKA-SafeMed_s{s}', 'best.model')
            if not os.path.exists(ck):
                ck = os.path.join(SAVED, f'AKA-SafeMed_s{s}', 'best.model')
            if not os.path.exists(ck):
                print('missing ckpt', ck, flush=True); continue
            m, mv = rub.run_safedrug(base, ck, s, aka=True, data=test)
            json.dump({'model': 'AKA-SafeMed', 'seed': s, 'ckpt': ck, 'patient': m, 'visit': mv},
                      open(out, 'w', encoding='utf-8'), indent=1)
            print('AKA-SafeMed', s, {k: round(v, 4) for k, v in m.items()}, flush=True)
    elif args.task == 'SafeDrug':
        for s in seeds:
            out = os.path.join(CLEAN_OUT, f'baseline_SafeDrug_{s}.json')
            if os.path.exists(out):
                continue
            ck = os.path.join(WS_SAVED, f'SafeDrug_s{s}', 'best.model')
            if not os.path.exists(ck):
                ck = os.path.join(SAVED, f'SafeDrug_s{s}', 'best.model')
            if not os.path.exists(ck):
                print('missing ckpt', ck, flush=True); continue
            m, mv = rub.run_safedrug(base, ck, s, aka=False, data=test)
            json.dump({'model': 'SafeDrug', 'seed': s, 'ckpt': ck, 'patient': m, 'visit': mv},
                      open(out, 'w', encoding='utf-8'), indent=1)
            print('SafeDrug', s, {k: round(v, 4) for k, v in m.items()}, flush=True)
    elif args.task == 'RETAIN':
        for s in seeds:
            out = os.path.join(CLEAN_OUT, f'baseline_RETAIN_{s}.json')
            if os.path.exists(out):
                continue
            ck = os.path.join(WS_SAVED, f'RETAIN_s{s}', 'best.model')
            if not os.path.exists(ck):
                print('missing ckpt', ck, flush=True); continue
            m, mv = rub.run_retain(base, ck, s, data=test)
            json.dump({'model': 'RETAIN', 'seed': s, 'ckpt': ck, 'patient': m, 'visit': mv},
                      open(out, 'w', encoding='utf-8'), indent=1)
            print('RETAIN', s, {k: round(v, 4) for k, v in m.items()}, flush=True)
    elif args.task == 'MICRON':
        # select best epoch on clean val for each seed
        for s in seeds:
            out = os.path.join(CLEAN_OUT, f'baseline_MICRON_{s}.json')
            if os.path.exists(out):
                continue
            d = os.path.join(SAVED, f'MICRON_s{s}')
            eps = epochs_in(d)
            if not eps:
                print('no checkpoints', d); continue
            cache_path = os.path.join(CLEAN_OUT, f'micron_val_s{s}.json')
            cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
            for e in sorted(eps):
                if str(e) in cache:
                    continue
                m, mv = rub.run_micron(base, eps[e], s, data=val)
                cache[str(e)] = float(m['jaccard'])
                json.dump(cache, open(cache_path, 'w'), indent=1)
                print(f'MICRON s{s} ep{e} val JA={m["jaccard"]:.4f}', flush=True)
            be = max(eps, key=lambda e: (cache[str(e)], e))
            m, mv = rub.run_micron(base, eps[be], s, data=test)
            json.dump({'model': 'MICRON', 'seed': s, 'ckpt': eps[be], 'epoch': be, 'patient': m, 'visit': mv},
                      open(out, 'w', encoding='utf-8'), indent=1)
            print('MICRON', s, 'ep', be, {k: round(v, 4) for k, v in m.items()}, flush=True)
    elif args.task == 'DNMDR':
        for s in seeds:
            out = os.path.join(CLEAN_OUT, f'baseline_DNMDR_{s}.json')
            if os.path.exists(out):
                continue
            d = os.path.join(DNMDR_SAVED, f'DNMDR_s{s}')
            eps = epochs_in(d)
            if not eps:
                print('no checkpoints', d); continue
            cache_path = os.path.join(CLEAN_OUT, f'dnmdr_val_s{s}.json')
            cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
            import subprocess
            env = dict(os.environ, KMP_DUPLICATE_LIB_OK='TRUE')
            # evaluate epochs on clean val by calling eval script in-process is complicated; use helper module
            sys.path.insert(0, os.path.join(HERE, 'dnmdr'))
            import importlib
            import eval_dnmdr_unified as ed
            for e in sorted(eps):
                if str(e) in cache:
                    continue
                m, mv = ed.run(base, eps[e], data=val)
                cache[str(e)] = float(m['jaccard'])
                json.dump(cache, open(cache_path, 'w'), indent=1)
                print(f'DNMDR s{s} ep{e} val JA={m["jaccard"]:.4f}', flush=True)
            be = max(eps, key=lambda e: (cache[str(e)], e))
            m, mv = ed.run(base, eps[be], data=test)
            json.dump({'model': 'DNMDR', 'seed': s, 'ckpt': eps[be], 'epoch': be, 'patient': m, 'visit': mv},
                      open(out, 'w', encoding='utf-8'), indent=1)
            print('DNMDR', s, 'ep', be, {k: round(v, 4) for k, v in m.items()}, flush=True)
    elif args.task == 'COGNet':
        for s in seeds:
            out = os.path.join(CLEAN_OUT, f'baseline_COGNet_{s}.json')
            if os.path.exists(out):
                continue
            d = os.path.join(SAVED, f'COGNet_s{s}')
            eps = epochs_in(d)
            if not eps:
                print('no checkpoints', d); continue
            cache_path = os.path.join(CLEAN_OUT, f'cognet_val_s{s}.json')
            cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
            # evaluate a fixed candidate list on clean val (beam search is slow)
            cand = sorted(set(e for e in (0, 3, 6, 10, 15, 25, 40, 70, 120, 196, max(eps)) if e in eps))
            for e in cand:
                if str(e) in cache:
                    continue
                t0 = time.time()
                m, mv = rub.run_cognet(base, eps[e], s, data=val)
                cache[str(e)] = float(m['jaccard'])
                json.dump(cache, open(cache_path, 'w'), indent=1)
                print(f'COGNet s{s} ep{e} val JA={m["jaccard"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
            be = max(eps, key=lambda e: (cache.get(str(e), -1), e))
            m, mv = rub.run_cognet(base, eps[be], s, data=test)
            json.dump({'model': 'COGNet', 'seed': s, 'ckpt': eps[be], 'epoch': be, 'patient': m, 'visit': mv},
                      open(out, 'w', encoding='utf-8'), indent=1)
            print('COGNet', s, 'ep', be, {k: round(v, 4) for k, v in m.items()}, flush=True)


if __name__ == '__main__':
    main()
