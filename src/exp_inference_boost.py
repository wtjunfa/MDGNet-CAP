# -*- coding: utf-8 -*-
"""零训练成本推理增强汇总实验：SWA 权重平均 + 多种子 logit 集成 + DDI 校准解码。

所有输入来自缓存（outputs/mdgnet_runs/decode_cache）：
  baseline_s{seed}_{split}.pkl      : 各 seed 验证集最优 checkpoint 的 logits
  ckpt_s{seed}_swa_{split}.pkl      : 各 seed 若干后期 checkpoint 权重平均（SWA）后的 logits

协议：
  - SWA 所用的 checkpoint 集合、阈值 τ、DDI 校准系数 λ 均在 data_eval 上选择；
  - data_test 仅用于最终报告；指标口径与 exp_emb_dim.eval_model 一致；
  - 患者级 paired bootstrap（2000 次）给出相对单种子基线的 95% CI 与双侧 p 值。
输出：
  outputs/mdgnet_runs/inference_boost_test_results.csv
  outputs/mdgnet_runs/inference_boost_report.md
"""
import os
import sys
import csv
import pickle

import numpy as np
import torch

sys.stdout.reconfigure(encoding='utf-8')
SRC = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC)
sys.path.insert(0, SRC)

import exp_decode_ddi as E
from exp_ensemble_decode import visit_metrics, patient_agg, bootstrap_diff

OUT_DIR = E.OUT_DIR
SEEDS = E.SEEDS
SWA_TAGS = {727: 's727_swa212428', 2023: 's2023_swa', 3407: 's3407_swa'}


def load_logits(path):
    with open(path, 'rb') as f:
        d = pickle.load(f)
    return torch.tensor(d['logits'], dtype=torch.float32), d['gt'], d['patient_lens']


def load_split(split):
    base = {}
    swa = {}
    gt = lens = None
    for s in SEEDS:
        lg, gt, lens = load_logits(os.path.join(E.CACHE_DIR, f'baseline_s{s}_{split}.pkl'))
        base[s] = lg
        lg2, _, _ = load_logits(os.path.join(E.CACHE_DIR, f'ckpt_{SWA_TAGS[s]}_{split}.pkl'))
        swa[s] = lg2
    ygt = np.zeros((len(gt), 131), dtype=np.float32)
    for i, g in enumerate(gt):
        ygt[i, g] = 1
    return {'base': base, 'swa': swa, 'y_gt': ygt, 'lens': lens, 'gt': gt}


def evaluate(logits, tau, lam, split_data):
    if lam and lam > 0:
        logits = E.apply_penalty(logits, lam, 1)
    prob = torch.sigmoid(logits).numpy()
    pred = (prob >= tau).astype(np.float32)
    vm = visit_metrics(pred, prob, split_data['y_gt'])
    return patient_agg(vm, split_data['lens'])


def main():
    data = {sp: load_split(sp) for sp in ['eval', 'test']}

    # 各单模型 / 单 SWA 模型
    single_base = {}
    single_swa = {}
    for sp in ['eval', 'test']:
        single_base[sp] = [evaluate(data[sp]['base'][s], 0.50, 0.0, data[sp]) for s in SEEDS]
        single_swa[sp] = [evaluate(data[sp]['swa'][s], 0.50, 0.0, data[sp]) for s in SEEDS]

    def ms(metrics_list):
        out = {}
        for k in ['jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med']:
            vals = [m[k] for m in metrics_list]
            out[k] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        return out

    # 集成 logits
    def ens_logits(sp, kind, lam=0.0):
        stack = torch.stack([data[sp][kind][s] for s in SEEDS], 0).mean(0)
        if lam > 0:
            stack = E.apply_penalty(stack, lam, 1)
        return stack

    # ---- 在 eval 上选 tau / lambda ----
    eval_grid = []
    for tau in [0.45, 0.50, 0.55, 0.60]:
        for lam in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
            m, _ = evaluate(ens_logits('eval', 'swa', lam), tau, 0.0, data['eval'])
            eval_grid.append({'tau': tau, 'lam': lam, **m})
    eval_base = ms([m for m, _ in single_base['eval']])
    best_any = max(eval_grid, key=lambda r: (round(r['jaccard'], 6), -r['ddi_rate']))
    cand_006 = [r for r in eval_grid if r['ddi_rate'] <= 0.06]
    best_006 = max(cand_006, key=lambda r: (round(r['jaccard'], 6), -r['ddi_rate'])) if cand_006 else None
    print(f"eval base: JA={eval_base['jaccard'][0]:.4f} DDI={eval_base['ddi_rate'][0]:.5f}")
    print(f"eval best SWA-ens: tau={best_any['tau']} lam={best_any['lam']} JA={best_any['jaccard']:.4f} DDI={best_any['ddi_rate']:.5f}")
    if best_006:
        print(f"eval best SWA-ens (DDI<=0.06): tau={best_006['tau']} lam={best_006['lam']} JA={best_006['jaccard']:.4f} DDI={best_006['ddi_rate']:.5f}")

    # ---- test 结果 ----
    rows = []          # for CSV
    summary = {}       # name -> (label, metrics dict, pat or list pats)
    base_pat_avg = {k: np.mean([p[k] for _, p in single_base['test']], axis=0)
                    for k in single_base['test'][0][1]}

    def add_single(name, label, pairs):
        st = ms([m for m, _ in pairs])
        pats = [p for _, p in pairs]
        summary[name] = {'label': label, 'stats': st, 'pats': pats, 'kind': 'single'}
        for (m, _), s in zip(pairs, SEEDS):
            rows.append({'config': name, 'setting': f'single_s{s}', 'seed': s, **m})

    def add_ens(name, label, tau, lam):
        m, pat = evaluate(ens_logits('test', 'swa', lam), tau, 0.0, data['test'])
        summary[name] = {'label': label, 'metrics': m, 'pat': pat, 'kind': 'ens'}
        rows.append({'config': name, 'setting': 'ensemble', 'seed': 0, **m})

    add_single('single_best', '基线单模型（验证集最优 ckpt，τ=0.50）', single_base['test'])
    add_single('single_best_tau055', '基线单模型（τ=0.55）',
               [evaluate(data['test']['base'][s], 0.55, 0.0, data['test']) for s in SEEDS])
    add_single('single_swa', '单模型 + SWA 权重平均（τ=0.50）', single_swa['test'])
    add_single('single_swa_tau055', '单模型 + SWA 权重平均（τ=0.55）',
               [evaluate(data['test']['swa'][s], 0.55, 0.0, data['test']) for s in SEEDS])
    # 非 SWA 3 种子集成（τ=0.55，eval 选出的原始集成配置）
    m_ens0, pat_ens0 = evaluate(torch.stack([data['test']['base'][s] for s in SEEDS], 0).mean(0),
                                0.55, 0.0, data['test'])
    summary['ens_best_tau055'] = {'label': '3 种子 logit 集成（原始 ckpt，τ=0.55）',
                                  'metrics': m_ens0, 'pat': pat_ens0, 'kind': 'ens'}
    rows.append({'config': 'ens_best_tau055', 'setting': 'ensemble', 'seed': 0, **m_ens0})
    # SWA 3 种子集成（τ=0.55）
    add_ens('ens_swa', f"3 种子 SWA 集成（τ={best_any['tau']}, λ=0）",
            best_any['tau'], 0.0)
    if best_006:
        add_ens('ens_swa_ddi006', f"3 种子 SWA 集成 + DDI 校准（τ={best_006['tau']}, λ={best_006['lam']}）",
                best_006['tau'], best_006['lam'])

    # ---- 显著性（相对 baseline single 3 种子平均患者级表现）----
    sig = {}
    for name in ['single_swa', 'ens_best_tau055', 'ens_swa', 'ens_swa_ddi006']:
        if name not in summary:
            continue
        s = summary[name]
        pat = s['pat'] if s['kind'] == 'ens' else None
        if pat is None:
            # 对单模型，用 3 seed 患者级数组平均
            pat = {k: np.mean([p[k] for p in s['pats']], axis=0) for k in s['pats'][0]}
        sig[name] = bootstrap_diff(base_pat_avg, pat, n_boot=2000, seed=42)

    # ---- CSV ----
    cols = ['config', 'setting', 'seed', 'jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med']
    with open(os.path.join(OUT_DIR, 'inference_boost_test_results.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ---- 报告 ----
    lines = ['# 推理期增强：SWA 权重平均 + 多种子集成 + DDI 校准解码（零训练成本）', '']
    lines.append('数据：MIMIC-IV 处理数据，data_test 1506 患者 / 3357 就诊。')
    lines.append('基线：原 MDGNet(sg_full) 3 个种子验证集最优权重（同数据、同代码、同划分）。')
    lines.append('超参选择：SWA checkpoint 集合、阈值 τ、DDI 校准系数 λ 均在 data_eval 上选择；data_test 仅用于报告。')
    lines.append('')
    lines.append('## 1. 主要结果（data_test，3 seeds 均值 ± std；集成为单一确定性输出）')
    lines.append('')
    lines.append('| 方法 | Jaccard | F1 | PRAUC | DDI rate | Avg#Drugs |')
    lines.append('|---|---|---|---|---|---|')
    for name in ['single_best', 'single_best_tau055', 'single_swa', 'single_swa_tau055',
                 'ens_best_tau055', 'ens_swa', 'ens_swa_ddi006']:
        if name not in summary:
            continue
        s = summary[name]
        if s['kind'] == 'single':
            st = s['stats']
            lines.append(f"| {s['label']} | {st['jaccard'][0]:.4f} ± {st['jaccard'][1]:.4f} | "
                         f"{st['avg_f1'][0]:.4f} ± {st['avg_f1'][1]:.4f} | {st['prauc'][0]:.4f} ± {st['prauc'][1]:.4f} | "
                         f"{st['ddi_rate'][0]:.5f} ± {st['ddi_rate'][1]:.5f} | {st['avg_med'][0]:.2f} ± {st['avg_med'][1]:.2f} |")
        else:
            m = s['metrics']
            lines.append(f"| {s['label']} | {m['jaccard']:.4f} | {m['avg_f1']:.4f} | {m['prauc']:.4f} | "
                         f"{m['ddi_rate']:.5f} | {m['avg_med']:.2f} |")
    lines.append('')
    lines.append('## 2. eval 上选出的配置（SWA 集成）')
    lines.append('')
    lines.append(f"- 最高 Jaccard：τ={best_any['tau']}, λ={best_any['lam']} | eval JA={best_any['jaccard']:.4f} "
                 f"F1={best_any['avg_f1']:.4f} DDI={best_any['ddi_rate']:.5f}")
    if best_006:
        lines.append(f"- DDI≤0.06 下最高 Jaccard：τ={best_006['tau']}, λ={best_006['lam']} | eval JA={best_006['jaccard']:.4f} "
                     f"F1={best_006['avg_f1']:.4f} DDI={best_006['ddi_rate']:.5f}")
    lines.append('')
    lines.append('## 3. 相对单模型基线的患者级 paired bootstrap（2000 次，95% CI）')
    lines.append('')
    lines.append('| 对比 | 指标 | 差值 | 95% CI | p (two-sided) |')
    lines.append('|---|---|---|---|---|')
    for name, res in sig.items():
        for k, label in [('jaccard', 'Jaccard'), ('avg_f1', 'F1'), ('prauc', 'PRAUC'),
                         ('ddi_rate', 'DDI rate'), ('avg_med', 'Avg#Drugs')]:
            v = res[k]
            lines.append(f"| {name} vs baseline | {label} | {v['diff']:+.5f} | "
                         f"[{v['ci_low']:+.5f}, {v['ci_high']:+.5f}] | {v['p_two_sided']:.4f} |")
    lines.append('')
    lines.append('## 4. 说明')
    lines.append('')
    lines.append('- SWA：对每个 seed 选取验证集 Jaccard 最高的 3 个已保存 checkpoint 做等权权重平均'
                 '（s727: ep21/24/28；s2023: ep25/30/35；s3407: ep28/29/44），得到单个可部署模型，推理成本不变。')
    lines.append('- 集成：对 3 个 SWA 模型的输出 logits 取平均后再经 sigmoid 与阈值 τ 二值化；推理成本为 3 倍。')
    lines.append('- DDI 校准：s\' = s - λ·(σ(s) D)，D 为 TWOSIDES DDI 邻接矩阵；λ 在验证集选择。')
    report_path = os.path.join(OUT_DIR, 'inference_boost_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print('\n=== data_test summary ===')
    for name in ['single_best', 'single_best_tau055', 'single_swa', 'single_swa_tau055',
                 'ens_best_tau055', 'ens_swa', 'ens_swa_ddi006']:
        if name not in summary:
            continue
        s = summary[name]
        if s['kind'] == 'single':
            st = s['stats']
            print(f"{name:18s} JA={st['jaccard'][0]:.4f}±{st['jaccard'][1]:.4f} F1={st['avg_f1'][0]:.4f} "
                  f"PRAUC={st['prauc'][0]:.4f} DDI={st['ddi_rate'][0]:.5f} Med={st['avg_med'][0]:.2f}")
        else:
            m = s['metrics']
            print(f"{name:18s} JA={m['jaccard']:.4f} F1={m['avg_f1']:.4f} PRAUC={m['prauc']:.4f} "
                  f"DDI={m['ddi_rate']:.5f} Med={m['avg_med']:.2f}")
    print(f'report: {report_path}')


if __name__ == '__main__':
    main()
