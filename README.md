# MDGNet

Molecular-Aware Safe Medication Recommendation with Dynamic DDI Constraints.

MDGNet 是一个面向电子健康记录（EHR）的用药推荐模型。它用分子图神经网络（MPNN）编码药物分子的结构信息，用循环编码器（GRU）建模患者的诊断、手术与药物历史，并通过约束组合生成机制与动态 DDI 损失在训练和推理过程中约束药物组合，兼顾推荐准确性与用药安全。

## 目录结构

```
.
├── src/           # 主模型代码
│   ├── MDGNet.py          # 主训练入口
│   ├── models.py          # 模型定义
│   ├── layers.py          # GAT / GCN 层
│   ├── util.py / utils.py # 数据处理与评估工具
│   ├── exp_*.py           # 消融 / 维度 / γ 敏感性 / 就诊次数实验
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

## 训练与评估

```bash
cd src
python MDGNet.py                # 训练主模型
python eval_sg_test.py          # 在测试集上评估
python eval_sg_all_test.py      # 消融 6 变体在测试集上的评估
python exp_emb_dim.py           # 维度实验
python exp_ddi_sensitivity.py   # γ（DDI 阈值）敏感性实验
python exp_num_visits.py        # 就诊次数实验
```

基线模型在 `baselines/` 目录下，各自有独立的训练入口（如 `python baselines/SafeDrug.py`）。

## 引用

如果使用了本代码，请引用对应的论文。
