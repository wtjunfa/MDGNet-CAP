# -*- coding: utf-8 -*-
"""Return the clean validation subset (506 unseen patients) of a record list.

Original split: train = data[:2/3], test = next 1/6, eval = last 1/6.
The benchmark file duplicates 1,000 training patients into both test and eval;
clean validation keeps only test-split patients whose record is not in train.
"""


def _sig(p):
    return tuple((tuple(sorted(v[0])), tuple(sorted(v[1])), tuple(sorted(v[2]))) for v in p)


def clean_val_patients(data):
    sp = int(len(data) * 2 / 3)
    ev = int(len(data[sp:]) / 2)
    train = data[:sp]
    test = data[sp:sp + ev]
    tr = set(_sig(p) for p in train)
    return [p for p in test if _sig(p) not in tr]


def clean_test_patients(data):
    sp = int(len(data) * 2 / 3)
    ev = int(len(data[sp:]) / 2)
    train = data[:sp]
    evl = data[sp + ev:]
    tr = set(_sig(p) for p in train)
    return [p for p in evl if _sig(p) not in tr]
