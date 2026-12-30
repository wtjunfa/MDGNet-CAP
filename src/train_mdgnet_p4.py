# -*- coding: utf-8 -*-
"""训练/评估 MDGNet-P4 v2（残差零初始化：就诊注意力池化 + 患者-药物交互打分头 + 用药史集合编码）。

与基线 MDGNet(sg_full) 保持完全一致的数据划分、超参、损失与评估口径：
  - 数据：records_final.pkl（9036 患者，前 2/3 训练，后 1/6 验证，再 1/6 测试）
  - 基线配置：--wo_llm --wo_transformer --wo_mol_agg --wo_ddi_personal（MPNN/用药史/DDI 组合生成保留）
  - emb_dim=512, lr=5e-4, epochs=50, target_ddi=0.06, ddi_lambda=2.0
  - loss = BCE + 0.05 * margin + ddi_lambda * (1 + slack) * loss_ddi
  - 每个 epoch 在验证集评估并按 Jaccard 保存 Epoch_* 模型与 history.pkl（与基线 MDGNet.py 完全同格式，
    可直接被 eval_mdgnet_p4_cal.py 用于 SWA/Cal 评估）；训练结束后在独立测试集上报告 best 权重指标。
  - 每个 epoch 结束原子写入 last.pt（模型 + 优化器 + RNG + history + best），可断点续训；
    进程可被 mdgnet_pause_control.py 即时冻结/恢复。

变体（variant）：
  p4     : 三项全开（attn_pool + interact_head + set_enc）
  attn   : 仅就诊注意力池化
  inter  : 仅患者-药物交互打分头
  set    : 仅用药史集合编码
  base   : 三项全关（与基线 MDGNet 逐位等价，用于回归检查）

用法（在 src 目录下）：
  python -B train_mdgnet_p4.py --variant p4 --seed 727 --epochs 50
  python -B train_mdgnet_p4.py --variant p4 --seed 727 --smoke
  python -B train_mdgnet_p4.py --variant p4 --seed 727 --eval_only
"""
import os
import sys
import json
import time
import gc
import argparse
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import dill
from torch.optim import Adam

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SRC_DIR)
sys.path.insert(0, SRC_DIR)

from models_p4 import MDGNetP4
from util import llprint, get_n_params
from exp_emb_dim import load_data, eval_model, calc_ddi_rate

SEEDS = [727, 2023, 3407]
TARGET_DDI = 0.06
DDI_LAMBDA = 2.0
LR = 5e-4
EPOCH = 50
EMB_DIM = 512

VARIANTS = {
    'p4':    dict(use_attn_pool=True,  use_interact_head=True,  use_set_enc=True),
    'attn':  dict(use_attn_pool=True,  use_interact_head=False, use_set_enc=False),
    'inter': dict(use_attn_pool=False, use_interact_head=True,  use_set_enc=False),
    'set':   dict(use_attn_pool=False, use_interact_head=False, use_set_enc=True),
    'base':  dict(use_attn_pool=False, use_interact_head=False, use_set_enc=False),
}

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Tee(object):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
            except Exception:
                pass
        return len(s)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def build_model(bundle, emb_dim, variant, device, args=None):
    cfg = VARIANTS[variant]
    model = MDGNetP4(
        bundle['voc_size'], bundle['ehr_adj'], bundle['ddi_adj'], bundle['ddi_mask_H'],
        bundle['MPNNSet'], bundle['N_fingerprint'], bundle['average_projection'],
        emb_dim=emb_dim, device=device,
        # 与基线 sg_full 重训完全一致的开关（见 outputs/MDGNet-主干重训清单.md）
        use_llm=False, use_transformer=False,
        use_mpnn=True, use_med_history=True,
        use_mol_agg=False, use_ddi_personal=False,
        use_set_gen=True,
        use_attn_pool=cfg['use_attn_pool'],
        use_interact_head=cfg['use_interact_head'],
        use_set_enc=cfg['use_set_enc'],
        interact_hidden=(128 if args is None else args.interact_hidden),
        use_prev_copy=(False if args is None else getattr(args, 'use_prev_copy', False)),
        copy_mode=('scalar' if args is None else getattr(args, 'copy_mode', 'scalar')),
    )
    return model


def _atomic_torch_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_dill_dump(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        dill.dump(obj, f, -1)
    os.replace(tmp, path)


def _write_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _rng_state():
    st = {
        'torch': torch.get_rng_state(),
        'numpy': np.random.get_state(),
    }
    if torch.cuda.is_available():
        st['cuda'] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st):
    if not st:
        return
    try:
        torch.set_rng_state(st['torch'])
        np.random.set_state(st['numpy'])
        if torch.cuda.is_available() and 'cuda' in st:
            torch.cuda.set_rng_state_all(st['cuda'])
    except Exception as e:
        print(f"[resume] RNG restore skipped: {e}")


def train(args):
    torch.cuda.empty_cache()
    gc.collect()

    data_dir = os.path.join(SRC_DIR, "..", "data", "mimic-iv")
    bundle = load_data()

    data_train = bundle['data_train']
    data_eval = bundle['data_eval']
    data_test = bundle['data_test']
    if getattr(args, 'clean_val', False):
        from clean_protocol import patient_sig
        tr_sig = set(patient_sig(p) for p in data_train)
        data_eval = [p for p in data_test if patient_sig(p) not in tr_sig]   # clean val (506)
        data_test = [p for p in bundle['data_eval'] if patient_sig(p) not in tr_sig]  # clean test (506)
    if args.max_train and args.max_train > 0:
        data_train = data_train[:args.max_train]
    if args.max_eval and args.max_eval > 0:
        data_eval = data_eval[:args.max_eval]
        data_test = data_test[:args.max_eval]

    voc_size = bundle['voc_size']
    ddi_adj = bundle['ddi_adj']

    out_dir = args.out_dir or os.path.join(SRC_DIR, "..", "saved", "MDGNet_P4",
                                           f"{args.variant}_s{args.seed}")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    last_path = os.path.join(out_dir, "last.pt")
    best_path = os.path.join(out_dir, "best.pt")
    history_pkl_path = os.path.join(out_dir, "history.pkl")
    history_json_path = os.path.join(out_dir, "history.json")
    result_path = os.path.join(out_dir, "test_metrics.json")

    log_f = open(os.path.join(out_dir, "train.log"), "a", encoding="utf-8")
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(old_stdout, log_f)
    sys.stderr = Tee(old_stderr, log_f)

    try:
        print(f"\n{'='*70}")
        print(f"MDGNet-P4 | variant={args.variant} | seed={args.seed} | dim={args.dim} "
              f"| epochs={args.epochs} | out={out_dir}")
        print(f"device={DEVICE} | attn_pool={VARIANTS[args.variant]['use_attn_pool']} "
              f"| interact_head={VARIANTS[args.variant]['use_interact_head']} "
              f"| set_enc={VARIANTS[args.variant]['use_set_enc']} | interact_hidden={args.interact_hidden}")
        print(f"train={len(data_train)} eval={len(data_eval)} test={len(data_test)}")
        print(f"{'='*70}")

        # ---- 随机种子（与基线 exp_emb_dim / MDGNet.py 一致）----
        torch.manual_seed(args.seed)
        np.random.seed(args.seed * 5 + 13)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        model = build_model(bundle, args.dim, args.variant, DEVICE, args)
        model.to(DEVICE)
        wd = float(getattr(args, 'weight_decay', 0.0))
        if wd > 0:
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=wd)
        else:
            optimizer = Adam(model.parameters(), lr=args.lr)
        n_params = get_n_params(model)
        n_extra = sum(p.numel() for n, p in model.named_parameters()
                      if n.startswith(('visit_pool', 'attn_pool_', 'interact_', 'set_')))
        print(f"params={n_params:,} (P4 extra={n_extra:,})")

        ema_state = None
        start_epoch = 0
        history = defaultdict(list)
        best_ja = 0.0
        best_metrics = None
        best_epoch = -1

        if args.resume and os.path.exists(last_path):
            ckpt = torch.load(last_path, map_location='cpu', weights_only=False)
            model.load_state_dict(ckpt['model_state'])
            optimizer.load_state_dict(ckpt['optimizer_state'])
            start_epoch = int(ckpt['epoch'])
            if ckpt.get('ema_state') is not None:
                ema_state = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt['ema_state'].items()}
            h = ckpt.get('history')
            if h is not None:
                history = defaultdict(list, h)
            best_ja = float(ckpt.get('best_ja', 0.0))
            best_metrics = ckpt.get('best_metrics')
            best_epoch = int(ckpt.get('best_epoch', -1))
            _set_rng_state(ckpt.get('rng'))
            print(f"[resume] last.pt: completed_epochs={start_epoch}, best_ja={best_ja:.4f} @epoch {best_epoch + 1}")
            del ckpt
            gc.collect()

        if args.init_ckpt and start_epoch == 0:
            _ick = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
            if isinstance(_ick, dict) and 'model_state' in _ick:
                _sd = _ick.get('ema_state') or _ick['model_state']
            else:
                _sd = _ick
            model.load_state_dict({k: (v.to(next(model.parameters()).device) if v.is_floating_point() else v.to(next(model.parameters()).device)) for k, v in _sd.items()})
            print(f"[init] loaded pretrained weights from {args.init_ckpt}")
            del _ick, _sd
            gc.collect()

        if args.ema_decay > 0 and ema_state is None:
            ema_state = {k: (v.detach().clone().float() if v.is_floating_point() else v.detach().clone()) for k, v in model.state_dict().items()}

        # ---- 训练 ----
        for epoch in range(start_epoch, args.epochs):
            if args.eval_only:
                break
            tic = time.time()
            model.train()
            for step, input in enumerate(data_train):
                for idx, adm in enumerate(input):
                    seq_input = input[: idx + 1]

                    def safe_seq(seq, max_size):
                        return [max(0, min(int(v), max_size - 1)) for v in seq]

                    for i, step_adm in enumerate(seq_input):
                        seq_input[i] = [
                            safe_seq(step_adm[0], voc_size[0]),
                            safe_seq(step_adm[1], voc_size[1]),
                            safe_seq(step_adm[2], voc_size[2]),
                            step_adm[3] if len(step_adm) > 3 else [],
                            step_adm[4] if len(step_adm) > 4 else [],
                        ]
                        if args.code_drop > 0:
                            for ci in (0, 1):
                                codes = seq_input[i][ci]
                                if len(codes) > 1:
                                    keep = np.random.rand(len(codes)) >= args.code_drop
                                    if not keep.any():
                                        keep[np.random.randint(len(codes))] = True
                                    seq_input[i][ci] = [c for c, k in zip(codes, keep) if k]

                    loss_bce_target = np.zeros((1, voc_size[2]))
                    loss_bce_target[:, adm[2]] = 1

                    loss_multi_target = np.full((1, voc_size[2]), -1)
                    for j, item in enumerate(adm[2]):
                        safe_item = max(0, min(int(item), voc_size[2] - 1))
                        loss_multi_target[0][j] = safe_item

                    result, loss_ddi = model(seq_input)

                    loss_bce = F.binary_cross_entropy_with_logits(
                        result, torch.FloatTensor(loss_bce_target).to(DEVICE)
                    )
                    loss_multi = F.multilabel_margin_loss(
                        F.sigmoid(result), torch.LongTensor(loss_multi_target).to(DEVICE)
                    )

                    result_np = F.sigmoid(result).detach().cpu().numpy()[0]
                    result_np[result_np >= 0.5] = 1
                    result_np[result_np < 0.5] = 0
                    y_label = np.where(result_np == 1)[0]
                    current_ddi_rate = calc_ddi_rate([[y_label]], ddi_adj)

                    loss_base = loss_bce + 0.05 * loss_multi
                    ddi_slack = max(0.0, current_ddi_rate - args.target_ddi) / args.target_ddi
                    loss = loss_base + args.ddi_lambda * (1.0 + ddi_slack) * loss_ddi

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    if ema_state is not None:
                        with torch.no_grad():
                            for k, v in model.state_dict().items():
                                if v.is_floating_point():
                                    ema_state[k].mul_(args.ema_decay).add_(v.detach().float(), alpha=1.0 - args.ema_decay)

                    del result, loss_ddi, loss_bce, loss_multi, loss
                    del result_np, y_label

                if step % 200 == 0:
                    llprint("\rtraining epoch {} step: {} / {}".format(epoch + 1, step + 1, len(data_train)))
            print()

            elapsed = time.time() - tic

            # ---- 验证（与基线 MDGNet.py 一致：每个 epoch 评估）----
            if epoch % args.eval_every == 0 or epoch == args.epochs - 1:
                t_ev = time.time()
                train_backup = None
                if ema_state is not None:
                    train_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    dev = next(model.parameters()).device
                    model.load_state_dict({k: (v.to(dev).to(next(model.parameters()).dtype) if v.is_floating_point() else v.to(dev)) for k, v in ema_state.items()})
                metrics = eval_model(model, data_eval, voc_size, ddi_adj)
                eval_time = time.time() - t_ev
                metrics = {k: float(v) for k, v in metrics.items()}

                history['ja'].append(metrics['jaccard'])
                history['ddi_rate'].append(metrics['ddi_rate'])
                history['avg_p'].append(metrics['avg_p'])
                history['avg_r'].append(metrics['avg_r'])
                history['avg_f1'].append(metrics['avg_f1'])
                history['prauc'].append(metrics['prauc'])
                history['med'].append(metrics['avg_med'])
                history['best_epoch'].append(best_epoch)

                improved = False
                if metrics['jaccard'] > best_ja:
                    best_ja = metrics['jaccard']
                    best_metrics = dict(metrics)
                    best_epoch = epoch
                    improved = True
                    # 与基线 MDGNet.py 同命名（0-based epoch），便于 SWA 自动选 checkpoint
                    ep_path = os.path.join(
                        out_dir,
                        f"Epoch_{epoch}_TARGET_{args.target_ddi:.2}_JA_{metrics['jaccard']:.4f}_"
                        f"DDI_{metrics['ddi_rate']:.4}.model")
                    _atomic_torch_save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ep_path)
                    _atomic_torch_save({
                        'epoch': epoch + 1,
                        'variant': args.variant,
                        'seed': args.seed,
                        'dim': args.dim,
                        'model_state': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        'eval_metrics': best_metrics,
                    }, best_path)

                _atomic_dill_dump(dict(history), history_pkl_path)
                _write_json({'epoch': epoch + 1, **metrics}, history_json_path.replace('.json', f'_{epoch+1}.json'))
                print(f"  epoch {epoch+1:3d} | JA={metrics['jaccard']:.4f} F1={metrics['avg_f1']:.4f} "
                      f"PRAUC={metrics['prauc']:.4f} DDI={metrics['ddi_rate']:.4f} "
                      f"Med={metrics['avg_med']:.1f} | train {elapsed:.1f}s eval {eval_time:.1f}s"
                      f"{' *best*' if improved else ''}")
                if train_backup is not None:
                    model.load_state_dict(train_backup)
                    train_backup = None
                model.train()
                if args.dim >= 512:
                    torch.cuda.empty_cache()
                    gc.collect()
            else:
                print(f"  epoch {epoch+1:3d} | train {elapsed:.1f}s (no eval)")

            # ---- 每个 epoch 结束保存可续训检查点（原子写入）----
            _atomic_torch_save({
                'epoch': epoch + 1,
                'variant': args.variant,
                'seed': args.seed,
                'dim': args.dim,
                'model_state': model.state_dict(),
                'ema_state': ({k: v.detach().cpu() for k, v in ema_state.items()} if ema_state is not None else None),
                'optimizer_state': optimizer.state_dict(),
                'history': dict(history),
                'best_ja': best_ja,
                'best_metrics': best_metrics,
                'best_epoch': best_epoch,
                'rng': _rng_state(),
            }, last_path)

        # ---- 训练结束：验证集 best 权重在独立测试集上评估 ----
        if os.path.exists(best_path):
            ckpt = torch.load(best_path, map_location='cpu', weights_only=False)
            model.load_state_dict(ckpt['model_state'])
            best_epoch = int(ckpt.get('epoch', best_epoch + 1)) - 1
            best_metrics = ckpt.get('eval_metrics', best_metrics)
            del ckpt
        else:
            print("[warn] no best.pt found; evaluating last model state")
        model.to(DEVICE)
        model.eval()
        test_metrics = eval_model(model, data_test, voc_size, ddi_adj)
        test_metrics = {k: float(v) for k, v in test_metrics.items()}
        result = {
            'variant': args.variant,
            'seed': args.seed,
            'dim': args.dim,
            'epochs': args.epochs,
            'params': int(n_params),
            'p4_extra_params': int(n_extra),
            'best_epoch': int(best_epoch + 1),
            'eval_metrics': best_metrics,
            'test_metrics': test_metrics,
            'train_size': len(data_train),
            'eval_size': len(data_eval),
            'test_size': len(data_test),
            'clean_val': bool(getattr(args, 'clean_val', False)),
            'use_prev_copy': bool(getattr(args, 'use_prev_copy', False)),
            'copy_mode': (str(getattr(args, 'copy_mode', 'scalar')) if getattr(args, 'use_prev_copy', False) else None),
            'weight_decay': float(getattr(args, 'weight_decay', 0.0)),
            'code_drop': float(getattr(args, 'code_drop', 0.0)),
            'ema_decay': float(getattr(args, 'ema_decay', 0.0)),
            'config': vars(args),
        }
        _write_json(result, result_path)
        print("\n" + "=" * 70)
        print(f"TEST [{args.variant} seed={args.seed}] best_epoch={best_epoch + 1}")
        print(f"  JA={test_metrics['jaccard']:.4f} F1={test_metrics['avg_f1']:.4f} "
              f"PRAUC={test_metrics['prauc']:.4f} DDI={test_metrics['ddi_rate']:.5f} "
              f"Med={test_metrics['avg_med']:.2f}")
        print(f"  saved: {result_path}")
        print("=" * 70)
        return result
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_f.close()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', type=str, default='p4', choices=list(VARIANTS.keys()))
    p.add_argument('--seed', type=int, default=727)
    p.add_argument('--dim', type=int, default=EMB_DIM)
    p.add_argument('--epochs', type=int, default=EPOCH)
    p.add_argument('--lr', type=float, default=LR)
    p.add_argument('--target_ddi', type=float, default=TARGET_DDI)
    p.add_argument('--ddi_lambda', type=float, default=DDI_LAMBDA)
    p.add_argument('--eval_every', type=int, default=1)
    p.add_argument('--interact_hidden', type=int, default=128)
    p.add_argument('--out_dir', type=str, default=None)
    p.add_argument('--resume', action='store_true', default=True)
    p.add_argument('--fresh', action='store_true', default=False,
                   help='ignore existing last.pt and train from scratch')
    p.add_argument('--eval_only', action='store_true', default=False)
    p.add_argument('--smoke', action='store_true', default=False)
    p.add_argument('--max_train', type=int, default=0)
    p.add_argument('--max_eval', type=int, default=0)
    p.add_argument('--clean_val', action='store_true', default=False,
                   help='evaluate/select on the deduplicated 506-patient validation set; test on 506 clean test patients')
    p.add_argument('--use_prev_copy', action='store_true', default=False,
                   help='add zero-initialised residual logit on previous-visit medications')
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--copy_mode', type=str, default='scalar', choices=['scalar', 'perdrug', 'scalar2', 'perdrug2', 'cond'])
    p.add_argument('--code_drop', type=float, default=0.0, help='randomly drop diagnosis/procedure codes during training')
    p.add_argument('--ema_decay', type=float, default=0.0, help='exponential moving average of weights (0=off)')
    p.add_argument('--init_ckpt', type=str, default='', help='initialise model weights from a pretrained checkpoint (warm-start fine-tuning)')
    args = p.parse_args()
    if args.fresh:
        args.resume = False
    if args.smoke:
        if args.max_train == 0:
            args.max_train = 20
        if args.max_eval == 0:
            args.max_eval = 20
        if args.epochs == EPOCH:
            args.epochs = 2
        if args.out_dir is None:
            args.out_dir = os.path.join(SRC_DIR, "..", "saved", "MDGNet_P4", "_smoke",
                                        f"{args.variant}_s{args.seed}")
    return args


if __name__ == '__main__':
    train(parse_args())
