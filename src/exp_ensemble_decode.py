# -*- coding: utf-8 -*-
"""零训练成本的推理期集成 + DDI 校准解码实验（基于缓存的基线 3 种子 logits）。

内容：
  1. 单种子基线（τ=0.5）
  2. 2 种子 logit 平均集成（3 种组合，给出 mean±std）
  3. 3 种子 logit 平均集成（τ 网格；prob 平均对照）
  4. 3 种子集成 + 推理期 DDI 惩罚校准（λ × τ 网格）
  5. 患者级 paired bootstrap（2000 次）给出相对单种子基线的 95% CI 与双侧 p 值

协议：超参（τ、λ）在 data_eval 上选择；data_test 仅用于最终报告。
输出：outputs/mdgnet_runs/ensemble_test_results.csv
      outputs/mdgnet_runs/ensemble_decode_report.md
"""
import os
import sys
import json
import csv
import itertools

import numpy as np
import torch

sys.stdout.reconfigure(encoding='utf-8')
SRC = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC)
sys.path.insert(0, SRC)

import exp_decode_ddi as E

OUT_DIR = E.OUT_DIR
SEEDS = E.SEEDS


def visit_metrics(pred_bin, prob, y_gt):
    """逐 visit 指标数组（与 eval_pred 同口径）。"""
    inter = (pred_bin * y_gt).sum(axis=1)
    pred_sum = pred_bin.sum(axis=1)
    gt_sum = y_gt.sum(axis=1)
    union = pred_sum + gt_sum - inter
    ja = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    prc = np.where(pred_sum > 0, inter / np.maximum(pred_sum, 1e-12), 0.0)
    rec = np.where(gt_sum > 0, inter / np.maximum(gt_sum, 1e-12), 0.0)
    den = prc + rec
    f1 = np.where(den > 0, 2 * prc * rec / np.maximum(den, 1e-12), 0.0)
    order = np.argsort(-prob, axis=1)
    y_sorted = np.take_along_axis(y_gt, order, axis=1)
    cum_tp = np.cumsum(y_sorted, axis=1)
    ranks = np.arange(1, prob.shape[1] + 1, dtype=np.float32)[None, :]
    ap = ((cum_tp / ranks) * y_sorted).sum(axis=1) / np.maximum(gt_sum, 1e-12)

    n = pred_bin.shape[0]
    ddi_cnt = np.zeros(n, dtype=np.float64)
    pair_cnt = np.zeros(n, dtype=np.float64)
    for i in range(n):
        meds = np.flatnonzero(pred_bin[i] > 0)
        k = len(meds)
        if k > 1:
            sub = E.DDI_ADJ[np.ix_(meds, meds)]
            ddi_cnt[i] = float(sub[np.triu_indices(k, 1)].sum())
            pair_cnt[i] = k * (k - 1) / 2.0
    return {'ja': ja, 'f1': f1, 'ap': ap, 'ddi': ddi_cnt, 'pairs': pair_cnt, 'med': pred_sum.astype(np.float64)}


def patient_agg(vm, lens):
    """按患者求均值（与 eval_model 一致），返回 (metrics_dict, patient-level arrays)。"""
    def pmean(arr):
        out, idx = [], 0
        for n in lens:
            out.append(arr[idx:idx + n].mean())
            idx += n
        return np.array(out)

    p_ja, p_f1, p_ap, p_med = pmean(vm['ja']), pmean(vm['f1']), pmean(vm['ap']), pmean(vm['med'])
    p_ddi, p_pairs = pmean(vm['ddi']), pmean(vm['pairs'])
    metrics = {
        'jaccard': float(p_ja.mean()), 'avg_f1': float(p_f1.mean()), 'prauc': float(p_ap.mean()),
        'ddi_rate': float(vm['ddi'].sum() / vm['pairs'].sum()) if vm['pairs'].sum() > 0 else 0.0,
        # 与 eval_model 一致：avg_med = 预测药物总数 / 就诊总数（visit-micro）
        'avg_med': float(vm['med'].mean()),
    }
    pat = {'ja': p_ja, 'f1': p_f1, 'ap': p_ap, 'med': p_med, 'ddi': p_ddi, 'pairs': p_pairs}
    return metrics, pat


def bootstrap_diff(base_pat, new_pat, n_boot=2000, seed=0):
    """患者级 paired bootstrap：new - base 的 95% CI 与双侧 p 值。"""
    rng = np.random.default_rng(seed)
    n = len(base_pat['ja'])
    idx = rng.integers(0, n, size=(n_boot, n))
    out = {}
    for k, label in [('ja', 'jaccard'), ('f1', 'avg_f1'), ('ap', 'prauc'), ('med', 'avg_med')]:
        d = new_pat[k] - base_pat[k]
        boots = d[idx].mean(axis=1)
        out[label] = {'diff': float(d.mean()), 'ci_low': float(np.percentile(boots, 2.5)),
                      'ci_high': float(np.percentile(boots, 97.5)),
                      'p_two_sided': float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))}
    # DDI: ratio of sums
    b_ddi = base_pat['ddi'][idx].sum(1) / np.maximum(base_pat['pairs'][idx].sum(1), 1e-12)
    n_ddi = new_pat['ddi'][idx].sum(1) / np.maximum(new_pat['pairs'][idx].sum(1), 1e-12)
    diff = n_ddi - b_ddi
    base_rate = base_pat['ddi'].sum() / max(base_pat['pairs'].sum(), 1e-12)
    new_rate = new_pat['ddi'].sum() / max(new_pat['pairs'].sum(), 1e-12)
    out['ddi_rate'] = {'diff': float(new_rate - base_rate),
                       'ci_low': float(np.percentile(diff, 2.5)),
                       'ci_high': float(np.percentile(diff, 97.5)),
                       'p_two_sided': float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))}
    return out


def make_configs():
    cfgs = []
    cfgs.append({'name': 'single_tau0.50', 'seeds': None, 'agg': 'single', 'tau': 0.50, 'lam': 0.0})
    cfgs.append({'name': 'single_tau0.55', 'seeds': None, 'agg': 'single', 'tau': 0.55, 'lam': 0.0})
    cfgs.append({'name': 'ens3_logit_tau0.50', 'seeds': tuple(range(3)), 'agg': 'logit', 'tau': 0.50, 'lam': 0.0})
    for tau in [0.45, 0.55, 0.60]:
        cfgs.append({'name': f'ens3_logit_tau{tau:.2f}', 'seeds': tuple(range(3)), 'agg': 'logit', 'tau': tau, 'lam': 0.0})
    cfgs.append({'name': 'ens3_prob_tau0.50', 'seeds': tuple(range(3)), 'agg': 'prob', 'tau': 0.50, 'lam': 0.0})
    for lam in [0.05, 0.10, 0.15, 0.20, 0.25]:
        for tau in [0.50, 0.55]:
            cfgs.append({'name': f'ens3_pen_lam{lam:.2f}_tau{tau:.2f}', 'seeds': tuple(range(3)),
                         'agg': 'logit', 'tau': tau, 'lam': lam})
    return cfgs


def score_config(caches, cfg, seed_idx=None):
    """返回 (metrics, patient_arrays)。caches: list of 3 split caches。"""
    if cfg['agg'] == 'single':
        idx = seed_idx if seed_idx is not None else 0
        logits = caches[idx]['logits']
    else:
        idxs = list(cfg['seeds']) if seed_idx is None else [seed_idx]
        stack = torch.stack([caches[i]['logits'] for i in idxs], 0)
        if cfg['agg'] == 'logit':
            logits = stack.mean(0)
        else:
            # prob average -> 用概率平均后再取 logit 便于统一阈值处理（概率直接比较）
            prob = torch.sigmoid(stack).mean(0)
            logits = torch.log(torch.clamp(prob, 1e-7, 1 - 1e-7)) - torch.log(torch.clamp(1 - prob, 1e-7, 1))
    if cfg.get('lam', 0.0) > 0:
        logits = E.apply_penalty(logits, cfg['lam'], 1)
    prob = torch.sigmoid(logits).numpy()
    pred = (prob >= cfg['tau']).astype(np.float32)
    vm = visit_metrics(pred, prob, caches[0]['y_gt'])
    metrics, pat = patient_agg(vm, caches[0]['lens'])
    return metrics, pat


def main():
    caches = {sp: [E.load_cache(s, sp) for s in SEEDS] for sp in ['eval', 'test']}
    cfgs = make_configs()

    # ---------- eval 选择 ----------
    eval_summary = {}
    print('evaluating configs on eval ...', flush=True)
    for cfg in cfgs:
        if cfg['agg'] == 'single':
            ms = [score_config(caches['eval'], cfg, seed_idx=i)[0] for i in range(3)]
            eval_summary[cfg['name']] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        else:
            m, _ = score_config(caches['eval'], cfg)
            eval_summary[cfg['name']] = m
    base_eval = eval_summary['single_tau0.50']
    print(f"eval single base: JA={base_eval['jaccard']:.4f} F1={base_eval['avg_f1']:.4f} "
          f"PRAUC={base_eval['prauc']:.4f} DDI={base_eval['ddi_rate']:.5f} Med={base_eval['avg_med']:.2f}")

    # 选择：
    #   ens_best_ja  : eval 上 Jaccard 最高（不限 DDI）
    #   ens_safe     : eval 上 DDI <= 单种子基线 DDI 且 Jaccard 最高
    #   ens_ddi006   : eval 上 DDI <= 0.06 且 Jaccard 最高
    ens_cfgs = [c for c in cfgs if c['agg'] != 'single']
    def pick(cond):
        cand = [c for c in ens_cfgs if cond(eval_summary[c['name']])]
        return max(cand, key=lambda c: eval_summary[c['name']]['jaccard']) if cand else None
    picks = {
        'ens_best_ja': pick(lambda m: True),
        'ens_safe': pick(lambda m: m['ddi_rate'] <= base_eval['ddi_rate'] + 1e-12),
        'ens_ddi006': pick(lambda m: m['ddi_rate'] <= 0.06),
    }
    print('selected on eval:')
    for k, c in picks.items():
        if c:
            m = eval_summary[c['name']]
            print(f"  {k}: {c['name']} | JA={m['jaccard']:.4f} F1={m['avg_f1']:.4f} "
                  f"PRAUC={m['prauc']:.4f} DDI={m['ddi_rate']:.5f} Med={m['avg_med']:.2f}")

    # ---------- test 评估 ----------
    test_rows = []
    test_detail = {}

    def add_test(name, cfg, label):
        if cfg['agg'] == 'single':
            ms, pats = [], []
            for i in range(3):
                m, pat = score_config(caches['test'], cfg, seed_idx=i)
                ms.append(m); pats.append(pat)
                test_rows.append({'config': name, 'setting': f'single_s{SEEDS[i]}', 'seed': SEEDS[i], **m})
            mean = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
            std = {k: float(np.std([m[k] for m in ms], ddof=1)) for k in ms[0]}
            test_detail[name] = {'label': label, 'mean': mean, 'std': std, 'pats': pats}
        else:
            m, pat = score_config(caches['test'], cfg)
            test_rows.append({'config': name, 'setting': 'ensemble', 'seed': 0, **m})
            # 2-seed 组合的稳定性（仅对 3-seed 配置做 leave-one-out 统计）
            combos = []
            for comb in itertools.combinations(range(3), 2):
                c2 = dict(cfg); c2['seeds'] = comb
                m2, _ = score_config(caches['test'], c2)
                combos.append(m2)
                test_rows.append({'config': name, 'setting': f'pair_{SEEDS[comb[0]]}_{SEEDS[comb[1]]}',
                                  'seed': 0, **m2})
            cmean = {k: float(np.mean([c[k] for c in combos])) for k in m}
            cstd = {k: float(np.std([c[k] for c in combos], ddof=1)) for k in m}
            test_detail[name] = {'label': label, 'mean': m, 'pair_mean': cmean, 'pair_std': cstd, 'pat': pat}

    cfg_by_name = {c['name']: c for c in cfgs}
    add_test('single_tau0.50', cfg_by_name['single_tau0.50'], '基线 MDGNet(sg_full)，单种子，τ=0.50')
    add_test('single_tau0.55', cfg_by_name['single_tau0.55'], '基线 MDGNet(sg_full)，单种子，τ=0.55')
    add_test('ens3_logit_tau0.50', cfg_by_name['ens3_logit_tau0.50'], '3 种子 logit 平均集成，τ=0.50')
    add_test('ens3_logit_tau0.55', cfg_by_name['ens3_logit_tau0.55'], '3 种子 logit 平均集成，τ=0.55')
    for k, c in picks.items():
        if c and c['name'] not in test_detail:
            add_test(c['name'], c, f"{k}: {c['name']}")

    # ---------- 显著性（相对单种子 τ=0.50 的 3 种子合并患者级 bootstrap）----------
    # 用每个种子的单模型患者级数组平均（3 种子合并的基线患者级表现）与集成比较
    base_pats = test_detail['single_tau0.50']['pats']
    # 构造与集成同长度的患者级基线数组（三种子平均）
    base_pat_avg = {k: np.mean([p[k] for p in base_pats], axis=0) for k in base_pats[0]}
    sig = {}
    for name in ['ens3_logit_tau0.55', 'ens3_logit_tau0.50'] + [c['name'] for c in picks.values() if c]:
        if name in test_detail and name not in sig and 'pat' in test_detail[name]:
            sig[name] = bootstrap_diff(base_pat_avg, test_detail[name]['pat'], n_boot=2000, seed=42)

    # ---------- 写 CSV ----------
    cols = ['config', 'setting', 'seed', 'jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med']
    with open(os.path.join(OUT_DIR, 'ensemble_test_results.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in test_rows:
            w.writerow(r)

    # ---------- 报告 ----------
    lines = ['# 推理期集成 + DDI 校准解码（零训练成本）', '']
    lines.append('基线：原 MDGNet(sg_full) 3 个种子 best 权重（同一 data_test：1506 患者 / 3357 就诊）。')
    lines.append('超参（τ、λ）在 data_eval 上选择；data_test 仅用于最终报告；指标口径与 eval_model 一致。')
    lines.append('')
    lines.append('## 1. 主要结果（data_test）')
    lines.append('')
    lines.append('| 方法 | Jaccard | F1 | PRAUC | DDI rate | Avg#Drugs |')
    lines.append('|---|---|---|---|---|---|')
    for name in ['single_tau0.50', 'single_tau0.55', 'ens3_logit_tau0.50', 'ens3_logit_tau0.55'] + \
                [c['name'] for c in picks.values() if c]:
        if name not in test_detail:
            continue
        d = test_detail[name]
        if 'std' in d:
            m, s = d['mean'], d['std']
            lines.append(f"| {d['label']} | {m['jaccard']:.4f} ± {s['jaccard']:.4f} | {m['avg_f1']:.4f} ± {s['avg_f1']:.4f} | "
                         f"{m['prauc']:.4f} ± {s['prauc']:.4f} | {m['ddi_rate']:.5f} ± {s['ddi_rate']:.5f} | "
                         f"{m['avg_med']:.2f} ± {s['avg_med']:.2f} |")
        else:
            m = d['mean']
            pm, ps = d.get('pair_mean'), d.get('pair_std')
            extra = f"（3 组 2 种子均值 {pm['jaccard']:.4f} ± {ps['jaccard']:.4f}）" if pm else ''
            lines.append(f"| {d['label']}{extra} | {m['jaccard']:.4f} | {m['avg_f1']:.4f} | {m['prauc']:.4f} | "
                         f"{m['ddi_rate']:.5f} | {m['avg_med']:.2f} |")
    lines.append('')
    lines.append('## 2. eval 上选出的配置')
    lines.append('')
    for k, c in picks.items():
        if c:
            m = eval_summary[c['name']]
            lines.append(f"- {k}: `{c['name']}` | eval JA={m['jaccard']:.4f} F1={m['avg_f1']:.4f} "
                         f"PRAUC={m['prauc']:.4f} DDI={m['ddi_rate']:.5f} Med={m['avg_med']:.2f}")
    lines.append('')
    if sig:
        lines.append('## 3. 相对单种子基线的患者级 paired bootstrap（2000 次，95% CI）')
        lines.append('')
        lines.append('| 对比 | 指标 | 差值 | 95% CI | p (two-sided) |')
        lines.append('|---|---|---|---|---|')
        for name, res in sig.items():
            for k, label in [('jaccard', 'Jaccard'), ('avg_f1', 'F1'), ('prauc', 'PRAUC'),
                             ('ddi_rate', 'DDI rate'), ('avg_med', 'Avg#Drugs')]:
                v = res[k]
                lines.append(f"| {name} vs single | {label} | {v['diff']:+.5f} | "
                             f"[{v['ci_low']:+.5f}, {v['ci_high']:+.5f}] | {v['p_two_sided']:.4f} |")
        lines.append('')
    report_path = os.path.join(OUT_DIR, 'ensemble_decode_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print('\n=== data_test main results ===')
    for name in ['single_tau0.50', 'single_tau0.55', 'ens3_logit_tau0.50', 'ens3_logit_tau0.55'] + \
                [c['name'] for c in picks.values() if c]:
        if name in test_detail:
            d = test_detail[name]
            m = d['mean']
            print(f"{name:26s} JA={m['jaccard']:.4f} F1={m['avg_f1']:.4f} PRAUC={m['prauc']:.4f} "
                  f"DDI={m['ddi_rate']:.5f} Med={m['avg_med']:.2f}")
    print(f'report: {report_path}')


if __name__ == '__main__':
    main()
