# -*- coding: utf-8 -*-
"""Retrain baselines with model selection on the clean (deduplicated) validation set.

Runs jobs with at most MAX_CONC current processes; logs to outputs/mdgnet_runs/clean_protocol/retrain_*.log
"""
import os, sys, time, json, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'
OUT = os.path.join(ROOT, 'outputs', 'mdgnet_runs', 'clean_protocol')
MAX_CONC = 3

JOBS = []
for seed in (727, 2023, 3407):
    JOBS.append(('RETAIN', 'Retain.py', f'RETAIN_s{seed}', seed, ['--cuda', '0']))
for seed in (727, 2023, 3407):
    JOBS.append(('AKA-SafeMed', 'AKA-SafeMed.py', f'AKA-SafeMed_s{seed}', seed, ['--cuda', '0']))
for seed in (727, 2023, 3407):
    JOBS.append(('SafeDrug', 'SafeDrug.py', f'SafeDrug_s{seed}', seed, ['--cuda', '0']))
for seed in (727, 2023, 3407):
    JOBS.append(('GAMENet', 'GAMENet.py', f'GAMENet_s{seed}', seed, ['--cuda', '0']))
for seed in (727,):
    JOBS.append(('MICRON', 'MICRON.py', f'MICRON_s{seed}', seed, []))


def main():
    os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK='TRUE', PYTHONUNBUFFERED='1')
    running = []
    pending = list(JOBS)
    status = {}
    while pending or running:
        while pending and len(running) < MAX_CONC:
            model, script, name, seed, extra = pending.pop(0)
            # skip if best.model already exists and is newer than the job start? no - always run
            log = os.path.join(OUT, f'retrain_{name}.log')
            cmd = [sys.executable, script, '--datadir', '../data/mimic-iv', '--model_name', name,
                   '--seed', str(seed), '--clean_val'] + extra
            fh = open(log, 'w', encoding='utf-8', errors='replace')
            p = subprocess.Popen(cmd, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT, env=env)
            running.append((p, name, fh, time.time()))
            print('start', name, flush=True)
        time.sleep(5)
        still = []
        for p, name, fh, t0 in running:
            rc = p.poll()
            if rc is None:
                still.append((p, name, fh, t0))
            else:
                fh.close()
                status[name] = {'rc': rc, 'minutes': round((time.time() - t0) / 60, 1)}
                print('done', name, 'rc', rc, status[name]['minutes'], 'min', flush=True)
                with open(os.path.join(OUT, 'retrain_status.json'), 'w', encoding='utf-8') as f:
                    json.dump(status, f, indent=1)
        running = still
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
