# -*- coding: utf-8 -*-
"""Standalone runner: evaluate a DNMDR checkpoint on mapped MIMIC-III test split."""
import os, sys, json, argparse, dill

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))
ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    args = ap.parse_args()
    import eval_dnmdr_unified as ed
    base = ed.load_base()
    rec = dill.load(open(os.path.join(ROOT, 'MDGNet_release', 'data', 'mimic-iii-mapped', 'records_final.pkl'), 'rb'))
    sp = int(len(rec) * 2 / 3); ev = int(len(rec[sp:]) / 2)
    test = rec[sp:sp + ev]
    m, mv = ed.run(base, args.ckpt, data=test)
    print(json.dumps({'patient': m, 'visit': mv}))
