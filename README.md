# MDGNet-CAP

Medication-Copy Gating and Regularized Ensembling for Molecular-Aware Safe Medication Recommendation.

MDGNet-CAP 是一个面向电子健康记录（EHR）的安全用药推荐模型。它在 MDGNet 主干（MPNN 编码药物分子结构、三路 GRU 编码诊断/手术/用药史、注意力读出与 DDI 感知组合生成、动态 DDI 损失）之上，引入残差门控就诊注意力池化、用药复制门控、训练期编码丢弃与权重 EMA，以及推理期的 SWA 权重平均、多种子 logit 集成与校准 DDI 解码。

## 目录结构

```
.
├── src/           # 主模型代码
│   ├── MDGNet.py          # MDGNet 主干训练入口
│   ├── models.py          # MDGNet 主干模型定义
│   ├── models_p4.py       # MDGNet-CAP 模型定义（注意力池化、复制门控）
│   ├── train_mdgnet_p4.py # MDGNet-CAP 训练入口
│   ├── eval_mdgnet_p4_cal.py / eval_mdgnet_cal.py  # SWA + 校准 DDI 解码评估
│   ├── clean_protocol.py / eval_clean_protocol.py # 去重协议与统一测试评估
│   ├── eval_cv.py         # 5 折交叉验证
│   ├── eval_mimic3_*.py   # MIMIC-III 外部验证
│   ├── layers.py          # GAT / GCN 层
│   ├── util.py / utils.py # 数据处理与评估工具
│   ├── exp_*.py           # 消融 / 维度 / γ 敏感性 / 校准与集成实验
│   └── eval_*.py          # 评估脚本
├── baselines/     # 9 个基线模型（LR/ECC/DNMDR/GAMENet/COGNet/MICRON/SafeDrug/RETAIN/AKA-SafeMed 等）
├── data/
│   └── mimic-iv/  # 预处理后的 MIMIC-IV 数据（records/voc/ddi/ehr 图）
└── requirements.txt
```

## 环境

- Python 3.9+
- PyTorch 2.x（CUDA 版本按显卡选择）
- 其余依赖见 `requirements.txt`

```bash
pip install -r requirements.txt
```

## 数据

`data/mimic-iv/` 里是预处理后的数据，运行脚本前保持如下相对路径即可（脚本假设在 `src/` 目录下执行）：

- `data/mimic-iv/records_final.pkl`、`voc_final.pkl`
- `data/mimic-iv/ddi_A_final.pkl`、`ehr_adj_final.pkl`

训练时会在 `data/mimic4_stats/` 下自动生成诊断/药物等条件概率统计文件，无需手动准备。

## 训练与评估（MDGNet 主干）

```bash
cd src
python MDGNet.py                # 训练 MDGNet 主干
python eval_sg_test.py          # 在测试集上评估
python eval_sg_all_test.py      # 消融 6 变体在测试集上的评估
python exp_emb_dim.py           # 维度实验
python exp_ddi_sensitivity.py   # γ（DDI 阈值）敏感性实验
python exp_num_visits.py        # 就诊次数实验
```

MDGNet-CAP（论文最终模型）的训练与评估命令见下方“MDGNet-CAP（论文最终模型）”一节。

基线模型在 `baselines/` 目录下，各自有独立的训练入口（如 `python baselines/SafeDrug.py`）。

## 引用

如果使用了本代码，请引用对应的论文。

---

## MDGNet-CAP（论文最终模型）

在 MDGNet 主干之上，MDGNet-CAP 增加了以下组件（对应论文 4.3–4.5 节与 5 节实验）：

- **残差门控就诊注意力池化**（`src/models_p4.py`）：对前缀就诊的拼接隐状态做加性注意力聚合，并以零初始化标量门控 α 残差叠加到当前隐状态；
- **用药复制门控**：将上一次就诊处方以零初始化系数 κ 作为残差加入药物 logit；
- **训练正则化**：嵌入维度 d=256、诊断/手术编码丢弃 0.15、权重 EMA（0.999）；
- **推理期增强**：按验证集 Jaccard 选取每个种子 top-3 checkpoint 做 SWA 权重平均；阈值化前施加校准 DDI 解码 `s' = s − λ A_DDI σ(s)`；可选 6 种子 logit 集成。

### 主要脚本

| 脚本 | 作用 |
| --- | --- |
| `src/models_p4.py` | MDGNet-CAP 模型定义（注意力池化、复制门控） |
| `src/train_mdgnet_p4.py` | 训练入口（`--variant attn --dim 256 --epochs 8 --clean_val --use_prev_copy --copy_mode scalar --code_drop 0.15 --ema_decay 0.999`） |
| `src/eval_mdgnet_p4_cal.py` | SWA + 校准 DDI 解码评估 |
| `src/clean_protocol.py` / `src/eval_clean_protocol.py` | 去重数据协议与统一测试评估 |
| `src/eval_baseline_test.py` / `src/eval_improve.py` | 基线统一评估与主结果汇总 |
| `src/exp_decode_ddi.py` / `src/exp_ensemble_decode.py` / `src/exp_inference_boost.py` | 校准 λ 扫描、集成与推理期增强实验 |
| `src/extract_logits.py` / `src/extract_logits_ckpt.py` | 导出各模型 logit 供集成/统计分析 |
| `src/eval_cv.py` | 5 折交叉验证 |
| `src/build_mimic3_mapped.py` / `src/eval_mimic3_zeroshot.py` / `src/eval_mimic3_ft.py` | MIMIC-III 词表映射、零样本与微调评估 |
| `src/stage0_improve.py` / `src/stage0_utils.py` | 消融与改进实验工具 |
| `baselines/dnmdr/`、`baselines/unified_eval.py`、`baselines/run_unified_baselines.py` | DNMDR 及统一口径基线评估 |

### 运行示例

```bash
cd src
python train_mdgnet_p4.py --variant attn --dim 256 --epochs 8 --clean_val \
    --use_prev_copy --copy_mode scalar --code_drop 0.15 --ema_decay 0.999 --seed 727
python eval_mdgnet_p4_cal.py --variant attn --seed 727 --base_dir ../saved/MDGNet_P4
python eval_cv.py --run_dir ../saved/cv/fold0
```

> 注意：MIMIC-III 映射数据（`data/mimic-iii-mapped/`）与模型权重（`saved/`）受数据使用协议与体积限制，不随仓库分发；请按 MIMIC-IV/MIMIC-III 官方流程申请数据后本地生成。
