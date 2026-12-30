# -*- coding: utf-8 -*-
"""Clean (deduplicated) evaluation protocol.

The benchmark file records_final.pkl contains 9,036 records but only 7,036
unique patients: 1,835 duplicate groups, each with one copy in the training
block (first 6,024 records) and one/two copies in the test/eval blocks.  This
module defines the leakage-free evaluation:

  train  = data[:6024]                       (6,024 unique patients)
  val    = unique patients of data_test      (506 patients, unseen in train)
  test   = unique patients of data_eval      (506 patients, unseen in train)

Patient signatures are tuples of per-visit (sorted diag, sorted proc, sorted med).
"""
import os, sys, json, pickle
import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC)
sys.path.insert(0, SRC)

ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'
OUT = os.path.join(ROOT, 'outputs', 'mdgnet_runs', 'clean_protocol')
os.makedirs(OUT, exist_ok=True)
SPLIT_FILE = os.path.join(OUT, 'clean_split.json')


def patient_sig(p):
    return tuple((tuple(sorted(v[0])), tuple(sorted(v[1])), tuple(sorted(v[2]))) for v in p)


def get_masks(data_train, data_test, data_eval):
    tr = set(patient_sig(p) for p in data_train)
    val_mask = np.array([patient_sig(p) not in tr for p in data_test], dtype=bool)
    test_mask = np.array([patient_sig(p) not in tr for p in data_eval], dtype=bool)
    return val_mask, test_mask


def save_split(bundle):
    val_mask, test_mask = get_masks(bundle['data_train'], bundle['data_test'], bundle['data_eval'])
    info = {
        'train_n': len(bundle['data_train']),
        'val_idx': [int(i) for i in np.flatnonzero(val_mask)],
        'test_idx': [int(i) for i in np.flatnonzero(test_mask)],
        'val_n': int(val_mask.sum()),
        'test_n': int(test_mask.sum()),
    }
    with open(SPLIT_FILE, 'w', encoding='utf-8') as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)
    return val_mask, test_mask


def load_split():
    with open(SPLIT_FILE, encoding='utf-8') as fh:
        return json.load(fh)


def clean_patients(data, mask):
    return [p for p, m in zip(data, mask) if m]
