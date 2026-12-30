# -*- coding: utf-8 -*-
"""Zero-shot evaluation of MIMIC-IV-trained baselines on mapped MIMIC-III test split."""
import os, sys, json, glob, dill, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); os.chdir(HERE)
ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'
from unified_eval import load_base, evaluate
import run_unified_baselines as rub
import clean_baselines as cb

OUT = os.path.join(ROOT, 'outputs', 'mdgnet_runs', 'external')
os.makedirs(OUT, exist_ok=True)
KEYS = ['jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med']


def mimic3_test():
    rec = dill.load(open(os.path.join(ROOT, 'MDGNet_release', 'data', 'mimic-iii-mapped', 'records_final.pkl'), 'rb'))
    sp = int(len(rec) * 2 / 3); ev = int(len(rec[sp:]) / 2)
    # load_data(): data_test = middle sixth, data_eval = last sixth; use middle sixth to match fine-tune test split
    return rec[sp:sp + ev]


def main():
    base = load_base()
    test = mimic3_test()
    print('MIMIC-III mapped test patients', len(test), 'visits', sum(len(p) for p in test), flush=True)
    res = {'split': 'mimic3_middle_sixth', 'n_patients': len(test), 'n_visits': sum(len(p) for p in test), 'baselines': {}}
    outf = os.path.join(OUT, 'mimic3_baselines_zeroshot.json')
    if os.path.exists(outf):
        try:
            old = json.load(open(outf, encoding='utf-8'))
            if old.get('n_patients') == res['n_patients'] and old.get('split') == res['split']:
                res['baselines'] = old.get('baselines', {})
                print('resume cached', list(res['baselines'].keys()), flush=True)
        except Exception:
            pass
    desk = r'C:/Users/JUNFA/Desktop/LLMDGTN_重新跑数据/baselines'
    saved = os.path.join(desk, 'baselines', 'saved')
    dn_saved = os.path.join(desk, 'dnmdr', 'saved')
    ws = os.path.join(HERE, 'saved')

    def run_model(name, fn):
        if name in res['baselines']:
            print('cached', name, flush=True); return
        t0 = time.time()
        try:
            m, mv = fn()
            res['baselines'][name] = {'patient': {k: float(m[k]) for k in KEYS}, 'visit': {k: float(mv[k]) for k in KEYS}, 'sec': round(time.time() - t0, 1)}
            print(name, {k: round(float(m[k]), 4) for k in KEYS}, flush=True)
            json.dump(res, open(outf, 'w', encoding='utf-8'), indent=1)
        except Exception as e:
            print('ERR', name, repr(e), flush=True)

    # LR / ECC (retrained on IV train, deterministic)
    for which in ('LR', 'ECC'):
        run_model(which, lambda w=which: cb.run_lr_ecc(base, w, test))

    # GAMENet / AKA-SafeMed / SafeDrug (original best.model, 2-3 seeds)
    for model, fn_name, seeds in [('GAMENet', 'run_gamenet', (2023, 3407)), ('AKA-SafeMed', 'run_safedrug', (727, 2023, 3407)), ('SafeDrug', 'run_safedrug', (2023, 3407))]:
        if model in res['baselines']:
            print('cached', model, flush=True); continue
        rows = []
        for s in seeds:
            ck = os.path.join(saved, f'{model}_s{s}', 'best.model')
            if not os.path.exists(ck):
                print('missing', ck, flush=True); continue
            if model == 'AKA-SafeMed':
                m, mv = rub.run_safedrug(base, ck, s, aka=True, data=test)
            elif model == 'SafeDrug':
                m, mv = rub.run_safedrug(base, ck, s, aka=False, data=test)
            else:
                m, mv = rub.run_gamenet(base, ck, s, data=test)
            rows.append((s, m, mv))
            print(model, s, {k: round(float(m[k]), 4) for k in KEYS}, flush=True)
        if rows:
            res['baselines'][model] = {'seeds': [r[0] for r in rows],
                                       'patient': {k: float(np.mean([r[1][k] for r in rows])) for k in KEYS},
                                       'patient_std': {k: float(np.std([r[1][k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0 for k in KEYS}}
            json.dump(res, open(outf, 'w', encoding='utf-8'), indent=1)

    # MICRON / COGNet / DNMDR: use clean-val selected checkpoint recorded in clean_protocol JSON
    cp = os.path.join(ROOT, 'outputs', 'mdgnet_runs', 'clean_protocol')
    for model, fn_name in [('MICRON', 'run_micron'), ('COGNet', 'run_cognet')]:
        if model in res['baselines']:
            print('cached', model, flush=True); continue
        rows = []
        for f in sorted(glob.glob(os.path.join(cp, f'baseline_{model}_*.json'))):
            rec = json.load(open(f, encoding='utf-8'))
            ck = rec.get('ckpt')
            s = rec.get('seed')
            if not ck or not os.path.exists(ck):
                print('missing ckpt', model, s, ck, flush=True); continue
            fn = getattr(rub, fn_name)
            m, mv = fn(base, ck, s, data=test)
            rows.append((s, m, mv))
            print(model, s, {k: round(float(m[k]), 4) for k in KEYS}, flush=True)
        if rows:
            res['baselines'][model] = {'seeds': [r[0] for r in rows],
                                       'patient': {k: float(np.mean([r[1][k] for r in rows])) for k in KEYS},
                                       'patient_std': {k: float(np.std([r[1][k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0 for k in KEYS}}
            json.dump(res, open(outf, 'w', encoding='utf-8'), indent=1)

    # RETAIN (workspace retrained, 3 seeds)
    rows = []
    if 'RETAIN' in res['baselines']:
        print('cached RETAIN', flush=True); rows = None
    if rows is not None:
        for s in (727, 2023, 3407):
            ck = os.path.join(ws, f'RETAIN_s{s}', 'best.model')
            if not os.path.exists(ck):
                print('missing', ck, flush=True); continue
            m, mv = rub.run_retain(base, ck, s, data=test)
            rows.append((s, m, mv))
            print('RETAIN', s, {k: round(float(m[k]), 4) for k in KEYS}, flush=True)
        if rows:
            res['baselines']['RETAIN'] = {'seeds': [r[0] for r in rows],
                                          'patient': {k: float(np.mean([r[1][k] for r in rows])) for k in KEYS},
                                          'patient_std': {k: float(np.std([r[1][k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0 for k in KEYS}}
            json.dump(res, open(outf, 'w', encoding='utf-8'), indent=1)

    # DNMDR (run in a clean subprocess to avoid module-name clashes with baselines/models.py)
    if 'DNMDR' not in res['baselines']:
        import subprocess
        rows = []
        for s in (2023, 3407):
            d = os.path.join(dn_saved, f'DNMDR_s{s}')
            fs = glob.glob(os.path.join(d, '*.model'))
            if not fs:
                print('missing DNMDR', d, flush=True); continue
            recf = os.path.join(cp, f'baseline_DNMDR_{s}.json')
            ck = json.load(open(recf, encoding='utf-8')).get('ckpt') if os.path.exists(recf) else max(fs)
            if not ck or not os.path.exists(ck):
                ck = max(fs)
            env = dict(os.environ, KMP_DUPLICATE_LIB_OK='TRUE')
            pr = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'dnmdr', 'run_mimic3_dnmdr.py'),
                                 '--ckpt', ck], cwd=os.path.join(HERE, 'dnmdr'),
                                capture_output=True, text=True, env=env)
            if pr.returncode != 0:
                print('DNMDR subprocess failed', pr.returncode, pr.stderr[-1500:], flush=True); continue
            line = [l for l in pr.stdout.strip().splitlines() if l.startswith('{')][-1]
            out = json.loads(line)
            m, mv = out['patient'], out['visit']
            rows.append((s, m, mv))
            print('DNMDR', s, {k: round(float(m[k]), 4) for k in KEYS}, flush=True)
        if rows:
            res['baselines']['DNMDR'] = {'seeds': [r[0] for r in rows],
                                         'patient': {k: float(np.mean([r[1][k] for r in rows])) for k in KEYS},
                                         'patient_std': {k: float(np.std([r[1][k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0 for k in KEYS}}
            json.dump(res, open(outf, 'w', encoding='utf-8'), indent=1)

    json.dump(res, open(os.path.join(OUT, 'mimic3_baselines_zeroshot.json'), 'w', encoding='utf-8'), indent=1)
    print('saved', os.path.join(OUT, 'mimic3_baselines_zeroshot.json'))


if __name__ == '__main__':
    main()
