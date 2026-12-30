# -*- coding: utf-8 -*-
"""推理期 DDI 感知解码/重排实验（零训练成本，基于缓存的基线 logits）。

策略：
  base              : 基线输出（τ=0.5）
  thresh            : 仅调整二值化阈值 τ
  penalty(λ)        : s' = s - λ · (σ(s) D)              （与模型内部 ddi_gen 同型）
  penalty_iter(λ,2) : 两次迭代 s_{t+1} = s_t - λ · (σ(s_t) D)
  greedy_conflict   : 按概率从高到低选药，与已选药物存在 DDI 则跳过（零 DDI 集合）

协议：
  - 所有超参（λ、τ）在 data_eval 上选择；
  - 选定的策略只在 data_test 上报告最终指标；
  - 指标口径与 exp_emb_dim.eval_model 完全一致（按患者分组的 visit 平均）。

输入缓存：outputs/mdgnet_runs/decode_cache/baseline_s{seed}_{split}.pkl
输出：outputs/mdgnet_runs/decode_eval_grid.csv
      outputs/mdgnet_runs/decode_test_results.csv
      outputs/mdgnet_runs/decode_report.md
"""
import os
import sys
import json
import pickle
import itertools

import numpy as np
import dill
import torch

sys.stdout.reconfigure(encoding='utf-8')
SRC = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC)
sys.path.insert(0, SRC)

from util import multi_label_metric

ROOT = r'C:/Users/JUNFA/CodeBuddy/20260505193136'
CACHE_DIR = os.path.join(ROOT, 'outputs', 'mdgnet_runs', 'decode_cache')
OUT_DIR = os.path.join(ROOT, 'outputs', 'mdgnet_runs')
SEEDS = [727, 2023, 3407]
DATA_DIR = os.path.join(SRC, '..', 'data', 'mimic-iv')

DDI_ADJ = np.array(dill.load(open(os.path.join(DATA_DIR, 'ddi_A_final.pkl'), 'rb'))).astype(np.float32)
D_T = torch.tensor(DDI_ADJ)


def load_cache(seed, split):
    with open(os.path.join(CACHE_DIR, f'baseline_s{seed}_{split}.pkl'), 'rb') as f:
        d = pickle.load(f)
    logits = torch.tensor(d['logits'], dtype=torch.float32)
    gt = d['gt']
    lens = d['patient_lens']
    y_gt = np.zeros((len(gt), logits.shape[1]), dtype=np.float32)
    for i, g in enumerate(gt):
        y_gt[i, g] = 1
    return {'logits': logits, 'gt': gt, 'lens': lens, 'y_gt': y_gt}


def _patient_mean(vals, lens):
    out = []
    idx = 0
    for n in lens:
        out.append(float(np.mean(vals[idx:idx + n])))
        idx += n
    return float(np.mean(out))


def eval_pred(pred_bin, prob, y_gt, lens):
    """与 eval_model 口径一致（按患者分组取 visit 平均，再对患者平均），向量化实现。

    逐 visit 指标与 util.multi_label_metric 数学等价：
      jaccard / avg_prc / avg_recall / avg_f1 为集合计数；PRAUC 为二分类 average precision
      （对无并列分数等于 sum_{k:y_k=1} precision@k / #pos）。
    """
    inter = (pred_bin * y_gt).sum(axis=1)
    pred_sum = pred_bin.sum(axis=1)
    gt_sum = y_gt.sum(axis=1)
    union = pred_sum + gt_sum - inter
    ja_row = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    prc_row = np.where(pred_sum > 0, inter / np.maximum(pred_sum, 1e-12), 0.0)
    rec_row = np.where(gt_sum > 0, inter / np.maximum(gt_sum, 1e-12), 0.0)
    denom = prc_row + rec_row
    f1_row = np.where(denom > 0, 2.0 * prc_row * rec_row / np.maximum(denom, 1e-12), 0.0)

    # 每行 average precision
    order = np.argsort(-prob, axis=1)
    y_sorted = np.take_along_axis(y_gt, order, axis=1)
    cum_tp = np.cumsum(y_sorted, axis=1)
    ranks = np.arange(1, prob.shape[1] + 1, dtype=np.float32)[None, :]
    precision = cum_tp / ranks
    ap_row = (precision * y_sorted).sum(axis=1) / np.maximum(gt_sum, 1e-12)

    ddi_cnt, pair_cnt = 0.0, 0.0
    for i in range(pred_bin.shape[0]):
        meds = np.flatnonzero(pred_bin[i] > 0)
        k = len(meds)
        if k > 1:
            sub = DDI_ADJ[np.ix_(meds, meds)]
            ddi_cnt += float(sub[np.triu_indices(k, 1)].sum())
            pair_cnt += k * (k - 1) / 2.0
    return {
        'jaccard': _patient_mean(ja_row, lens),
        'avg_f1': _patient_mean(f1_row, lens),
        'prauc': _patient_mean(ap_row, lens),
        'ddi_rate': float(ddi_cnt / pair_cnt) if pair_cnt > 0 else 0.0,
        'avg_med': float(pred_bin.sum(axis=1).mean()),
    }


def apply_penalty(logits, lam, iters=1):
    if lam == 0:
        return logits
    s = logits
    for _ in range(iters):
        p = torch.sigmoid(s)
        s = s - lam * (p @ D_T)
    return s


def greedy_conflict_free(logits, threshold=0.5):
    prob = torch.sigmoid(logits).numpy()
    pred = np.zeros_like(prob, dtype=np.float32)
    order = np.argsort(-prob, axis=1)
    for i in range(prob.shape[0]):
        chosen = []
        for j in order[i]:
            if prob[i, j] < threshold:
                break
            if any(DDI_ADJ[j, c] > 0 for c in chosen):
                continue
            chosen.append(int(j))
        pred[i, chosen] = 1
    return pred


def run_config(cache, cfg):
    """返回该配置在 cache 上的指标。cfg: dict(name, kind, lam, tau, iters)"""
    logits = cache['logits']
    tau = cfg.get('tau', 0.5)
    if cfg['kind'] == 'greedy':
        pred = greedy_conflict_free(logits, threshold=tau)
        prob = torch.sigmoid(logits).numpy()
    else:
        if cfg['kind'] == 'penalty':
            s = apply_penalty(logits, cfg['lam'], cfg.get('iters', 1))
        else:
            s = logits
        prob = torch.sigmoid(s).numpy()
        pred = (prob >= tau).astype(np.float32)
    return eval_pred(pred, prob, cache['y_gt'], cache['lens'])


def configs_eval_grid():
    cfgs = []
    # 基线 + 阈值
    for tau in [0.40, 0.45, 0.50, 0.55, 0.60]:
        cfgs.append({'name': f'base_tau{tau:.2f}', 'kind': 'base', 'tau': tau})
    # 单步 penalty × tau
    for lam in [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00]:
        for tau in [0.45, 0.50, 0.55]:
            cfgs.append({'name': f'pen_lam{lam:.2f}_tau{tau:.2f}', 'kind': 'penalty',
                         'lam': lam, 'tau': tau, 'iters': 1})
    # 两次迭代
    for lam in [0.50, 1.00, 1.50, 2.00]:
        cfgs.append({'name': f'pen2_lam{lam:.2f}_tau0.50', 'kind': 'penalty',
                     'lam': lam, 'tau': 0.50, 'iters': 2})
    # 贪心冲突消除
    cfgs.append({'name': 'greedy_tau0.50', 'kind': 'greedy', 'tau': 0.50})
    return cfgs


def mean_std(vals):
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def summarize(rows, seeds, keys=('jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med')):
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r['seed'] in seeds]
        out[k] = mean_std(vals)
    return out


def main():
    splits = ['eval', 'test']
    caches = {sp: {s: load_cache(s, sp) for s in SEEDS} for sp in splits}

    # ---------- 1. eval 网格搜索 ----------
    grid_cfgs = configs_eval_grid()
    eval_rows = []
    print(f'evaluating {len(grid_cfgs)} configs on eval split ...', flush=True)
    for ci, cfg in enumerate(grid_cfgs):
        for s in SEEDS:
            m = run_config(caches['eval'][s], cfg)
            eval_rows.append({'split': 'eval', 'config': cfg['name'], 'kind': cfg['kind'],
                              'lam': cfg.get('lam', 0.0), 'tau': cfg.get('tau', 0.5),
                              'iters': cfg.get('iters', 1), 'seed': s, **m})
        if (ci + 1) % 10 == 0:
            print(f'  {ci+1}/{len(grid_cfgs)} done', flush=True)

    # 汇总 eval
    summary_rows = []
    for cfg in grid_cfgs:
        rows = [r for r in eval_rows if r['config'] == cfg['name']]
        st = summarize(rows, SEEDS)
        summary_rows.append({'config': cfg['name'], **{k: v for k, v in cfg.items() if k != 'name'},
                             **{f'{k}_mean': st[k][0] for k in st},
                             **{f'{k}_std': st[k][1] for k in st}})
    base_eval = next(r for r in summary_rows if r['config'] == 'base_tau0.50')
    print(f"eval base: JA={base_eval['jaccard_mean']:.4f} F1={base_eval['avg_f1_mean']:.4f} "
          f"PRAUC={base_eval['prauc_mean']:.4f} DDI={base_eval['ddi_rate_mean']:.5f} "
          f"Med={base_eval['avg_med_mean']:.2f}")

    # 选出候选配置（在 eval 上选）：
    #   A) 安全性不劣于基线（DDI <= base）下 Jaccard 最高
    #   B) DDI <= 0.06（训练目标）下 Jaccard 最高
    #   C) 贪心零 DDI 集合
    #   D) eval Jaccard 最高（不限 DDI，供参考）
    def pick(cond):
        cand = [r for r in summary_rows if cond(r)]
        return max(cand, key=lambda r: r['jaccard_mean']) if cand else None

    picks = {
        'A_safe_best_ja': pick(lambda r: r['ddi_rate_mean'] <= base_eval['ddi_rate_mean'] + 1e-12
                               and r['config'] != 'base_tau0.50'),
        'B_target_ddi_006_best_ja': pick(lambda r: r['ddi_rate_mean'] <= 0.06),
        'C_greedy_zero_ddi': next(r for r in summary_rows if r['config'] == 'greedy_tau0.50'),
        'D_max_ja_any': pick(lambda r: True),
    }
    print('\nselected on eval:')
    for k, r in picks.items():
        if r:
            print(f"  {k}: {r['config']} | JA={r['jaccard_mean']:.4f} F1={r['avg_f1_mean']:.4f} "
                  f"PRAUC={r['prauc_mean']:.4f} DDI={r['ddi_rate_mean']:.5f} Med={r['avg_med_mean']:.2f}")

    # ---------- 2. 在 test 上评估基线 + 候选配置 ----------
    sel_cfgs = [{'name': 'base_tau0.50', 'kind': 'base', 'tau': 0.50}]
    seen = {'base_tau0.50'}
    for r in picks.values():
        if r and r['config'] not in seen:
            cfg = {'name': r['config'], 'kind': r['kind'], 'tau': r.get('tau', 0.5)}
            if 'lam' in r:
                cfg['lam'] = r['lam']
            if 'iters' in r:
                cfg['iters'] = r['iters']
            sel_cfgs.append(cfg)
            seen.add(r['config'])

    test_rows = []
    for cfg in sel_cfgs:
        for s in SEEDS:
            m = run_config(caches['test'][s], cfg)
            test_rows.append({'split': 'test', 'config': cfg['name'], 'kind': cfg['kind'],
                              'lam': cfg.get('lam', 0.0), 'tau': cfg.get('tau', 0.5),
                              'iters': cfg.get('iters', 1), 'seed': s, **m})

    # 也把单步 penalty 的 Pareto 曲线（λ 网格，τ=0.5）在 test 上跑出来供画图
    pareto_cfgs = [{'name': f'pen_lam{l:.2f}_tau0.50', 'kind': 'penalty', 'lam': l, 'tau': 0.50, 'iters': 1}
                   for l in [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00]]
    for cfg in pareto_cfgs:
        if cfg['name'] in seen:
            continue
        for s in SEEDS:
            m = run_config(caches['test'][s], cfg)
            test_rows.append({'split': 'test', 'config': cfg['name'], 'kind': cfg['kind'],
                              'lam': cfg.get('lam', 0.0), 'tau': cfg.get('tau', 0.5),
                              'iters': cfg.get('iters', 1), 'seed': s, **m})

    # ---------- 3. 保存 CSV ----------
    import csv
    cols = ['split', 'config', 'kind', 'lam', 'tau', 'iters', 'seed',
            'jaccard', 'avg_f1', 'prauc', 'ddi_rate', 'avg_med']
    with open(os.path.join(OUT_DIR, 'decode_eval_grid.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in eval_rows:
            w.writerow(r)
    with open(os.path.join(OUT_DIR, 'decode_test_results.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in test_rows:
            w.writerow(r)

    # ---------- 4. 报告 ----------
    def fmt(r):
        return (f"| {r['label']} | {r['jaccard'][0]:.4f} ± {r['jaccard'][1]:.4f} | "
                f"{r['avg_f1'][0]:.4f} ± {r['avg_f1'][1]:.4f} | {r['prauc'][0]:.4f} ± {r['prauc'][1]:.4f} | "
                f"{r['ddi_rate'][0]:.5f} ± {r['ddi_rate'][1]:.5f} | {r['avg_med'][0]:.2f} ± {r['avg_med'][1]:.2f} |")

    lines = ['# 推理期 DDI 感知解码/重排实验结果', '']
    lines.append('数据：MIMIC-IV 处理数据，data_test 1506 患者 / 3357 就诊；基线为原 MDGNet(sg_full) 3 seeds best 权重。')
    lines.append('超参在 data_eval（1506 患者）上选择，data_test 仅用于最终报告。指标口径与 eval_model 一致。')
    lines.append('')
    lines.append('## 1. 基线 vs 选定策略（data_test，3 seeds 均值 ± std）')
    lines.append('')
    lines.append('| 方法 | Jaccard | F1 | PRAUC | DDI rate | Avg#Drugs |')
    lines.append('|---|---|---|---|---|---|')
    label_map = {
        'base_tau0.50': '基线（MDGNet sg_full，τ=0.5）',
        'A_safe_best_ja': 'A: 安全性不劣于基线的最优 Jaccard',
        'B_target_ddi_006_best_ja': 'B: DDI≤0.06 下最优 Jaccard',
        'C_greedy_zero_ddi': 'C: 贪心零 DDI 集合',
        'D_max_ja_any': 'D: eval 上最高 Jaccard（不限 DDI）',
    }
    rows_for_report = []
    # 基线
    rows_for_report.append(('base', 'base_tau0.50'))
    for k in ['A_safe_best_ja', 'B_target_ddi_006_best_ja', 'C_greedy_zero_ddi', 'D_max_ja_any']:
        if picks.get(k):
            rows_for_report.append((k, picks[k]['config']))
    # 去重配置
    used = set()
    test_summary = {}
    for label, cname in rows_for_report:
        if cname in used:
            continue
        used.add(cname)
        rows = [r for r in test_rows if r['config'] == cname]
        st = summarize(rows, SEEDS)
        test_summary[cname] = st
        disp = label_map.get(label, label) + f' (`{cname}`)'
        lines.append(fmt({'label': disp, **st}))
    lines.append('')
    lines.append('## 2. eval 上选出的配置（含超参）')
    lines.append('')
    for k, r in picks.items():
        if r:
            lines.append(f"- {label_map[k]}: `{r['config']}` | eval JA={r['jaccard_mean']:.4f} "
                         f"F1={r['avg_f1_mean']:.4f} DDI={r['ddi_rate_mean']:.5f} Med={r['avg_med_mean']:.2f}")
    lines.append('')
    lines.append('## 3. 单步 penalty 的 Pareto 曲线（data_test，λ 网格，τ=0.5）')
    lines.append('')
    lines.append('| λ | Jaccard | F1 | PRAUC | DDI rate | Avg#Drugs |')
    lines.append('|---|---|---|---|---|---|')
    for l in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00]:
        cname = 'base_tau0.50' if l == 0 else f'pen_lam{l:.2f}_tau0.50'
        rows = [r for r in test_rows if r['config'] == cname]
        if not rows:
            continue
        st = summarize(rows, SEEDS)
        lines.append(f"| {l:.2f} | {st['jaccard'][0]:.4f} | {st['avg_f1'][0]:.4f} | {st['prauc'][0]:.4f} | "
                     f"{st['ddi_rate'][0]:.5f} | {st['avg_med'][0]:.2f} |")
    lines.append('')
    report_path = os.path.join(OUT_DIR, 'decode_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    # 打印摘要
    print('\n=== data_test summary (3 seeds mean ± std) ===')
    for label, cname in rows_for_report:
        if cname in test_summary:
            st = test_summary[cname]
            print(f"{label:28s} {cname:24s} JA={st['jaccard'][0]:.4f}±{st['jaccard'][1]:.4f} "
                  f"F1={st['avg_f1'][0]:.4f} PRAUC={st['prauc'][0]:.4f} "
                  f"DDI={st['ddi_rate'][0]:.5f} Med={st['avg_med'][0]:.2f}")
    print(f'\nreport: {report_path}')


if __name__ == '__main__':
    main()
