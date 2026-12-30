# -*- coding: utf-8 -*-
"""Build a MIMIC-III external-validation dataset in MIMIC-IV index space.

MIMIC-III records/vocab come from armr2-main/data/mimic-iii (JSON). Codes are
mapped by name to the MIMIC-IV vocabulary; unmapped codes are dropped. Records
are deduplicated by patient signature. Files (records + copied IV vocab/DDI/MPNN
resources) are written to data/mimic-iii-mapped so that load_data() can read
them via MDGNET_DATA_DIR.
"""
import os, sys, json, dill, shutil, collections
import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SRC, '..', '..'))
IV = os.path.join(ROOT, 'MDGNet_release', 'data', 'mimic-iv')
III = r'C:/Users/JUNFA/Desktop/armr2-main/data/mimic-iii'
OUT = os.path.join(ROOT, 'MDGNet_release', 'data', 'mimic-iii-mapped')
os.makedirs(OUT, exist_ok=True)


def sig(p):
    return tuple((tuple(sorted(v[0])), tuple(sorted(v[1])), tuple(sorted(v[2]))) for v in p)


def main():
    rec3 = json.load(open(os.path.join(III, 'records_final.json')))
    v3 = json.load(open(os.path.join(III, 'voc_final.json')))
    v4 = dill.load(open(os.path.join(IV, 'voc_final.pkl'), 'rb'))
    maps = {}
    for key in ('diag_voc', 'pro_voc', 'med_voc'):
        i2w3 = v3[key]['idx2word']
        i2w4 = v4[key].idx2word
        name2id4 = {str(name): int(i) for i, name in i2w4.items()}
        maps[key] = {int(i): name2id4.get(str(name)) for i, name in i2w3.items()}
    mapped, stats = [], {'records_in': len(rec3), 'tokens': {}, 'mapped': {}}
    seen = set()
    dropped = 0
    for p in rec3:
        newp = []
        for v in p:
            nv = []
            for ci, key in enumerate(('diag_voc', 'pro_voc', 'med_voc')):
                out = []
                for c in v[ci]:
                    stats['tokens'][key] = stats['tokens'].get(key, 0) + 1
                    m = maps[key].get(int(c))
                    if m is not None:
                        out.append(m)
                        stats['mapped'][key] = stats['mapped'].get(key, 0) + 1
                nv.append(out)
            newp.append(nv)
        s = sig(newp)
        if s in seen:
            dropped += 1
            continue
        seen.add(s)
        mapped.append(newp)
    # shuffle-free split (2/3 train, 1/6 val, 1/6 test)
    dill.dump(mapped, open(os.path.join(OUT, 'records_final.pkl'), 'wb'))
    for f in ('voc_final.pkl', 'ehr_adj_final.pkl', 'ddi_A_final.pkl', 'ddi_mask_H.pkl', 'atc3toSMILES.pkl'):
        src = os.path.join(IV, f)
        dst = os.path.join(OUT, f)
        if not os.path.exists(dst):
            shutil.copyfile(src, dst)
    stats['unique_patients'] = len(mapped)
    stats['dropped_duplicates'] = dropped
    stats['visits'] = int(sum(len(p) for p in mapped))
    stats['coverage'] = {k: round(stats['mapped'][k] / max(1, stats['tokens'][k]), 4) for k in stats['tokens']}
    json.dump(stats, open(os.path.join(OUT, 'mapping_stats.json'), 'w'), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
