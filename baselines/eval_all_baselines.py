# -*- coding: utf-8 -*-
"""Evaluate all baselines on the fixed MDGNet eval split (patient-macro protocol).

Each model keeps its official inference rule (thresholds, decoding); the data
split, evaluation set and metric aggregation are identical across models and
match the MDGNet-CAP protocol.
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

DESK = r'C:/Users/JUNFA/Desktop/LLMDGTN_重新跑数据/baselines'
SAVED = os.path.join(DESK, 'baselines', 'saved')
DNMDR_SAVED = os.path.join(DESK, 'dnmdr', 'saved')
WS_SAVED = os.path.join(HERE, 'saved')


def pick_best(dirpath):
    fs = glob.glob(os.path.join(dirpath, '*.model'))
    def score(f):
        m = re.search(r'JA_([0-9.]+)', os.path.basename(f))
        return float(m.group(1)) if m else -1.0
    return max(fs, key=score)


def run_lr_ecc(base, which):
    """LR / ECC are deterministic given the split; train on the fixed split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.multioutput import ClassifierChain

    def create_dataset(data, diag_voc, pro_voc, med_voc):
        i1_len = len(diag_voc.idx2word)
        i2_len = len(pro_voc.idx2word)
        output_len = len(med_voc.idx2word)
        input_len = i1_len + i2_len
        X, y = [], []
        for patient in data:
            for visit in patient:
                x = np.zeros(input_len)
                x[visit[0]] = 1
                x[np.array(visit[1]) + i1_len] = 1
                o = np.zeros(output_len)
                o[visit[2]] = 1
                X.append(x); y.append(o)
        return np.array(X), np.array(y)

    voc = base['voc']
    diag_voc, pro_voc, med_voc = voc['diag_voc'], voc['pro_voc'], voc['med_voc']
    train_X, train_y = create_dataset(base['train'], diag_voc, pro_voc, med_voc)
    eval_X, eval_y = create_dataset(base['eval'], diag_voc, pro_voc, med_voc)
    if which == 'LR':
        clf = OneVsRestClassifier(LogisticRegression())
        clf.fit(train_X, train_y)
        prob = clf.predict_proba(eval_X)
        pred = clf.predict(eval_X)
    else:
        col_sum = train_y.sum(axis=0)
        valid = np.where((col_sum > 0) & (col_sum < len(train_y)))[0]
        clf = ClassifierChain(LogisticRegression(max_iter=1000))
        clf.fit(train_X, train_y[:, valid])
        pv = clf.predict_proba(eval_X)
        dv = clf.predict(eval_X)
        prob = np.zeros_like(eval_y); prob[:, valid] = pv
        pred = np.zeros_like(eval_y); pred[:, valid] = dv
    prob = prob.astype(np.float32); pred = pred.astype(np.float32)
    # regroup visits into patients
    preds, idx = [], 0
    for patient in base['eval']:
        pat = []
        for v in patient:
            pat.append((eval_y[idx].astype(np.float32), pred[idx], prob[idx]))
            idx += 1
        preds.append(pat)
    return evaluate(preds, base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='', help='comma list of Model_seed')
    args = ap.parse_args()
    base = load_base()
    outdir = OUT
    os.makedirs(outdir, exist_ok=True)

    specs = []
    for s in (727, 2023, 3407):
        specs.append(('GAMENet', s, os.path.join(SAVED, 'GAMENet_s%d' % s), 'best'))
        specs.append(('AKA-SafeMed', s, os.path.join(SAVED, 'AKA-SafeMed_s%d' % s), 'best'))
        specs.append(('SafeDrug', s, os.path.join(SAVED, 'SafeDrug_s%d' % s), 'best'))
        specs.append(('MICRON', s, os.path.join(SAVED, 'MICRON_s%d' % s), 'best'))
        specs.append(('COGNet', s, os.path.join(SAVED, 'COGNet_s%d' % s), 'best'))
        specs.append(('DNMDR', s, os.path.join(DNMDR_SAVED, 'DNMDR_s%d' % s), 'best'))
        # retrained baselines live in the workspace saved/ directory
        specs.append(('RETAIN', s, os.path.join(WS_SAVED, 'RETAIN_s%d' % s), 'best'))
        specs.append(('SafeDrug', s, os.path.join(WS_SAVED, 'SafeDrug_s%d' % s), 'best'))
        specs.append(('MICRON', s, os.path.join(WS_SAVED, 'MICRON_s%d' % s), 'best'))

    done = set()
    for model, s, d, mode in specs:
        tag = '%s_%d' % (model, s)
        if args.only and tag not in args.only.split(','):
            continue
        # prefer workspace retrain over legacy when both exist
        if model in ('RETAIN', 'SafeDrug', 'MICRON') and d.startswith(WS_SAVED) and os.path.isdir(d):
            pass
        elif model in ('RETAIN', 'SafeDrug', 'MICRON'):
            # skip legacy dirs (RETAIN legacy was trained on 1000 patients; SafeDrug/MICRON s727 legacy missing)
            if s == 727 and not d.startswith(WS_SAVED):
                continue
            if model == 'RETAIN' and not d.startswith(WS_SAVED):
                continue
            if not os.path.isdir(d):
                continue
        if not os.path.isdir(d):
            continue
        outfile = os.path.join(outdir, tag + '.json')
        if os.path.exists(outfile):
            print('skip existing', tag, flush=True)
            continue
        if tag in done:
            continue
        if mode == 'best':
            if model in ('GAMENet', 'AKA-SafeMed', 'SafeDrug', 'RETAIN'):
                ck = os.path.join(d, 'best.model')
            else:
                ck = pick_best(d)
        if not os.path.exists(ck):
            print('no ckpt', tag, d, flush=True)
            continue
        t0 = time.time()
        print('run', tag, ck, flush=True)
        if model == 'GAMENet':
            m, mv = rub.run_gamenet(base, ck, s)
        elif model == 'SafeDrug':
            m, mv = rub.run_safedrug(base, ck, s, aka=False)
        elif model == 'AKA-SafeMed':
            m, mv = rub.run_safedrug(base, ck, s, aka=True)
        elif model == 'RETAIN':
            m, mv = rub.run_retain(base, ck, s)
        elif model == 'MICRON':
            m, mv = rub.run_micron(base, ck, s)
        elif model == 'COGNet':
            m, mv = rub.run_cognet(base, ck, s)
        elif model == 'DNMDR':
            import subprocess
            res = subprocess.check_output([sys.executable, os.path.join(HERE, 'dnmdr', 'eval_dnmdr_unified.py'), '--ckpt', ck, '--seed', str(s)], env=dict(os.environ, KMP_DUPLICATE_LIB_OK='TRUE'))
            line = res.decode('utf-8', 'replace').strip().splitlines()[-1]
            obj = json.loads(line)
            m, mv = obj['patient'], obj['visit']
        else:
            raise ValueError(model)
        rec = {'model': model, 'seed': s, 'ckpt': ck, 'patient': m, 'visit': mv, 'sec': round(time.time() - t0, 1)}
        with open(outfile, 'w', encoding='utf-8') as fh:
            json.dump(rec, fh, ensure_ascii=False, indent=2)
        print('saved', tag, {k: round(v, 4) for k, v in m.items()}, flush=True)

    for which in ('LR', 'ECC'):
        outfile = os.path.join(outdir, which + '.json')
        if args.only and which not in args.only.split(','):
            continue
        if os.path.exists(outfile):
            print('skip existing', which)
            continue
        t0 = time.time()
        m, mv = run_lr_ecc(base, which)
        rec = {'model': which, 'seed': 0, 'ckpt': 'retrained_on_fixed_split', 'patient': m, 'visit': mv, 'sec': round(time.time() - t0, 1)}
        with open(outfile, 'w', encoding='utf-8') as fh:
            json.dump(rec, fh, ensure_ascii=False, indent=2)
        print('saved', which, {k: round(v, 4) for k, v in m.items()}, flush=True)


if __name__ == '__main__':
    main()
