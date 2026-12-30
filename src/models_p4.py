# -*- coding: utf-8 -*-
"""MDGNet-P4（v2，残差零初始化版）：在 MDGNet 主干上加入三项结构改进（可单独开关）。

v1 失败原因（p4_s727 验证 JA 0.6133 vs 基线 0.6711）：注意力池化把末状态与池化结果相加
（患者表征×2）改变了 query 尺度，集合编码用 LayerNorm 输出替换求和编码（幅度约×4）改变了
GRU 输入分布，训练从第 1 个 epoch 起就偏离主干轨道；交互头 scale 停在 0.0047 几乎不生效。
v2 改为「零初始化残差门控」：三项在初始化时对输出的贡献严格为 0，与基线逐位等价，
只有当训练确实降低损失时才会逐步增大，理论上不会比主干更差。

P4 三项（v2）：
  1) use_attn_pool     就诊级注意力池化：patient_repr = h_last + alpha * pooled，alpha 零初始化。
  2) use_interact_head 患者–药物交互打分头：logit_j += MLP([h, d_j, h⊙d_j])，末层零初始化。
  3) use_set_enc       用药史集合编码：i3 = sum(emb) + beta * LayerNorm(Attn(q, emb))，beta 零初始化。

其余（MPNN、ATC-3 L2 融合、注意力读出、DDI 感知组合生成、动态 DDI 损失、个性化 DDI 容忍度等）
与 models.MDGNet 完全一致；训练/评估口径与基线 sg_full 一致。
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from models import GCN, GraphAT, MaskLinear, MolecularGraphNeuralNetwork


class MDGNetP4(nn.Module):
    def __init__(
            self,
            vocab_size,
            ehr_adj,
            ddi_adj,
            ddi_mask_H,
            MPNNSet,
            N_fingerprints,
            average_projection,
            emb_dim=64,
            device=torch.device("cuda:0"),
            use_llm=True,
            use_transformer=True,
            use_mpnn=True,
            use_med_history=True,
            use_mol_agg=True,
            use_ddi_personal=True,
            use_set_gen=True,
            dm_cond_matrix=None,
            use_reuse=False,
            use_copy=False,
            use_attn_pool=False,
            use_interact_head=False,
            use_set_enc=False,
            interact_hidden=128,
            use_prev_copy=False,
            copy_mode='scalar',
    ):
        super(MDGNetP4, self).__init__()
        self.vocab_size = vocab_size
        self.device = device
        self.emb_dim = emb_dim
        self.use_llm = use_llm
        self.use_transformer = use_transformer
        self.use_mpnn = use_mpnn
        self.use_med_history = use_med_history
        self.use_mol_agg = use_mol_agg
        self.use_ddi_personal = use_ddi_personal
        self.use_set_gen = use_set_gen

        # ---- P4 开关 ----
        self.use_attn_pool = use_attn_pool
        self.use_interact_head = use_interact_head
        self.use_set_enc = use_set_enc
        self.interact_hidden = interact_hidden

        self.embeddings = nn.ModuleList([nn.Embedding(vocab_size[i], emb_dim) for i in range(3)])
        for embedding_layer in self.embeddings:
            nn.init.xavier_uniform_(embedding_layer.weight)

        self.dropout = nn.Dropout(p=0.5)
        self.encoders = nn.ModuleList([nn.GRU(emb_dim, emb_dim * 2, batch_first=True) for _ in range(2)])
        self.m_encoders = nn.ModuleList([nn.GRU(emb_dim, emb_dim, batch_first=True)])

        # query 输入 = 诊断 GRU(2*emb_dim) + 手术 GRU(2*emb_dim) + 药物历史 GRU(emb_dim)
        query_dim = 5 * emb_dim if use_med_history else 4 * emb_dim
        self.query = nn.Sequential(nn.ReLU(), nn.Linear(query_dim, emb_dim))

        med_num = vocab_size[2]
        self.gcn = GCN(voc_size=med_num, emb_dim=emb_dim, adj=ehr_adj, device=device)
        self.ehr_gcn = GraphAT(voc_size=med_num, emb_dim=emb_dim, adj=ehr_adj, device=device)
        self.ddi_gcn = GraphAT(voc_size=med_num, emb_dim=emb_dim, adj=ddi_adj, device=device)
        self.inter = nn.Parameter(torch.FloatTensor(1)).to(device)
        nn.init.constant_(self.inter, 0.5)

        self.w5 = nn.Parameter(torch.FloatTensor(1)).to(device)
        nn.init.constant_(self.w5, 0.5)

        # 可学习 LLM 融合权重（初始 0.5，与原固定权重一致）
        self.llm_fuse_weight = nn.Parameter(torch.tensor(0.5, device=device))
        # 分子相似度聚合权重（方向1：分子结构驱动的药物交互）
        self.mol_agg_weight = nn.Parameter(torch.tensor(0.5, device=device))
        # 患者状态感知的 DDI 容忍度头（方向：个性化 DDI 约束）
        self.ddi_tol_head = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, 1))
        # 约束组合生成的 DDI 冲突权重
        self.ddi_gen_weight = nn.Parameter(torch.tensor(0.5, device=device))

        self.bipartite_transform = nn.Sequential(nn.Linear(emb_dim, ddi_mask_H.shape[1]))
        self.bipartite_output = MaskLinear(ddi_mask_H.shape[1], med_num, False)
        self.mask_H_transform = nn.Sequential(nn.Linear(ddi_mask_H.shape[1], emb_dim))

        if use_mpnn:
            self.MPNN_molecule_Set = list(zip(*MPNNSet))
            self.mpn = MolecularGraphNeuralNetwork(
                N_fingerprints, emb_dim, layer_hidden=2, device=device
            )
            self.average_projection = average_projection.to(device)
            self.drug_embedding = nn.Embedding(med_num, emb_dim).to(device)
            nn.init.xavier_uniform_(self.drug_embedding.weight)
        else:
            self.drug_embedding = nn.Embedding(med_num, emb_dim).to(device)
            nn.init.xavier_uniform_(self.drug_embedding.weight)

        self.tensor_ddi_adj = torch.FloatTensor(ddi_adj).to(device)
        self.tensor_ddi_mask_H = torch.FloatTensor(ddi_mask_H).to(device)
        self.output = nn.Sequential(nn.ReLU(), nn.Linear(emb_dim * 2, med_num))

        # 诊断→药物共现先验（无泄露：全局统计 P(药物|诊断)，只用当前诊断引导预测）
        if dm_cond_matrix is not None:
            self.register_buffer('dm_cond_matrix', torch.FloatTensor(dm_cond_matrix).to(device))
            self.prior_alpha = nn.Parameter(torch.tensor(0.5, device=device))
        else:
            self.dm_cond_matrix = None
            self.prior_alpha = None

        # 历史药物复用（无泄露：只用历史 visit 的药物，患者慢性病常重复开药）
        if use_reuse:
            self.reuse_alpha = nn.Parameter(torch.tensor(0.5, device=device))
        else:
            self.reuse_alpha = None

        # 复制机制（copy mechanism）：用当前 query 对历史药物做注意力，精准复用
        if use_copy:
            self.copy_gate = nn.Parameter(torch.tensor(0.5, device=device))
        else:
            self.copy_gate = None

        self.d_multi_head_attention = nn.MultiheadAttention(embed_dim=emb_dim, num_heads=4)
        self.p_multi_head_attention = nn.MultiheadAttention(embed_dim=emb_dim, num_heads=4)
        self.key_output = nn.Linear(med_num, med_num)
        self.key_layernorm = nn.LayerNorm(med_num)

        # 预训练 LLM 药物嵌入（SapBERT 医学概念嵌入，768 维）
        if use_llm:
            llm_emb_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "..", "data", "output", "drug_sapbert_embedding.pt"
            )
            self.drug_llm_emb = torch.load(llm_emb_path, map_location=device)[:med_num]
            self.drug_llm_emb = F.normalize(self.drug_llm_emb, p=2, dim=1)
            llm_dim = self.drug_llm_emb.shape[1]
            self.llm_proj = nn.Linear(llm_dim, emb_dim).to(device)

        if use_transformer:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=emb_dim, nhead=4, dim_feedforward=128,
                dropout=0.1, activation="relu", batch_first=True
            ).to(device)
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1).to(device)

        # ---- P4-1 就诊级注意力池化（残差零初始化：alpha=0 时与主干逐位一致）----
        if use_attn_pool:
            self.visit_pool_w = nn.Linear(query_dim, emb_dim)
            self.visit_pool_v = nn.Linear(emb_dim, 1, bias=False)
            self.attn_pool_alpha = nn.Parameter(torch.zeros(1, device=device))

        # ---- P4-2 患者–药物交互打分头（末层零初始化：初始输出 0，与主干逐位一致）----
        if use_interact_head:
            self.interact_mlp = nn.Sequential(
                nn.Linear(3 * emb_dim, interact_hidden),
                nn.ReLU(),
                nn.Linear(interact_hidden, 1),
            )
            nn.init.zeros_(self.interact_mlp[-1].weight)
            nn.init.zeros_(self.interact_mlp[-1].bias)

        # ---- P4-3 用药史集合编码（残差零初始化：beta=0 时与主干逐位一致）----
        if use_set_enc:
            self.set_query = nn.Parameter(torch.randn(1, 1, emb_dim, device=device) * 0.02)
            self.set_attn = nn.MultiheadAttention(emb_dim, num_heads=4, dropout=0.1, batch_first=True).to(device)
            self.set_norm = nn.LayerNorm(emb_dim).to(device)
            self.set_beta = nn.Parameter(torch.zeros(1, device=device))

        # ---- 复制门控：上一次就诊用药的零初始化残差 logit ----
        self.prev_copy_gamma = None
        self.copy_mode = copy_mode if use_prev_copy else None
        if use_prev_copy:
            if copy_mode == 'scalar':
                self.prev_copy_gamma = nn.Parameter(torch.zeros(1, device=device))
            elif copy_mode == 'perdrug':
                self.prev_copy_gamma = nn.Parameter(torch.zeros(self.vocab_size[2], device=device))
            elif copy_mode == 'scalar2':
                self.prev_copy_gamma = nn.Parameter(torch.zeros(2, device=device))
            elif copy_mode == 'perdrug2':
                self.prev_copy_gamma = nn.Parameter(torch.zeros(2, self.vocab_size[2], device=device))
            elif copy_mode == 'cond':
                self.prev_copy_gamma = nn.Parameter(torch.zeros(1, device=device))
                self.prev_copy_w = nn.Parameter(torch.zeros(emb_dim, device=device))
            else:
                raise ValueError(copy_mode)

        self.init_weights()

    def forward(self, input):
        med_num = self.vocab_size[2]

        safe_input = []
        for adm in input:
            d_safe = [max(0, min(int(x), self.vocab_size[0] - 1)) for x in adm[0]]
            p_safe = [max(0, min(int(x), self.vocab_size[1] - 1)) for x in adm[1]]
            m_safe = [max(0, min(int(x), med_num - 1)) for x in adm[2]]
            safe_adm = [d_safe, p_safe, m_safe]
            if len(adm) > 3:
                safe_adm.append(adm[3])
            if len(adm) > 4:
                safe_adm.append(adm[4])
            safe_input.append(safe_adm)
        input = safe_input

        i1_seq, i2_seq, i3_seq = [], [], []

        def sum_embedding(emb):
            return emb.sum(1).unsqueeze(0)

        for i, adm in enumerate(input):
            i1 = sum_embedding(
                self.dropout(self.embeddings[0](torch.LongTensor(adm[0]).unsqueeze(0).to(self.device))))
            i2 = sum_embedding(
                self.dropout(self.embeddings[1](torch.LongTensor(adm[1]).unsqueeze(0).to(self.device))))
            # 药物历史编码：历史用药信息有助于下一次用药推荐
            # 【防泄露】当前(最后一个)visit 的药物是预测目标，必须屏蔽
            if i == len(input) - 1:
                i3 = torch.zeros(1, 1, self.emb_dim).to(self.device)
            elif len(adm[2]) > 0:
                if self.use_set_enc:
                    # 集合编码：可学习查询向量对本次就诊的用药集合做多头注意力 + 残差 + LayerNorm，
                    # 以零初始化系数 beta 叠加到原求和编码上（beta=0 时与主干完全一致）
                    e = self.dropout(self.embeddings[2](torch.LongTensor(adm[2]).unsqueeze(0).to(self.device)))
                    q = self.set_query.expand(1, -1, -1)
                    out, _ = self.set_attn(q, e, e)
                    set_vec = self.set_norm(q + out)
                    i3 = sum_embedding(e) + self.set_beta * set_vec
                else:
                    i3 = sum_embedding(
                        self.dropout(self.embeddings[2](torch.LongTensor(adm[2]).unsqueeze(0).to(self.device))))
            else:
                i3 = torch.zeros(1, 1, self.emb_dim).to(self.device)
            i1_seq.append(i1)
            i2_seq.append(i2)
            i3_seq.append(i3)
        i1_seq = torch.cat(i1_seq, dim=1)
        i2_seq = torch.cat(i2_seq, dim=1)
        i3_seq = torch.cat(i3_seq, dim=1)
        o1, _ = self.encoders[0](i1_seq)
        o2, _ = self.encoders[1](i2_seq)
        if self.use_med_history:
            o3, _ = self.m_encoders[0](i3_seq)
            patient_representations = torch.cat([o1, o2, o3], dim=-1).squeeze(0)
        else:
            patient_representations = torch.cat([o1, o2], dim=-1).squeeze(0)

        if self.use_attn_pool:
            # 注意力池化（对前缀就诊做 softmax，天然因果），以零初始化系数 alpha 残差叠加到末状态
            # （alpha=0 时与主干完全一致）
            scores = self.visit_pool_v(torch.tanh(self.visit_pool_w(patient_representations)))  # [L, 1]
            attn = torch.softmax(scores, dim=0)
            pooled = (attn * patient_representations).sum(0, keepdim=True)  # [1, D]
            patient_representations = patient_representations[-1:] + self.attn_pool_alpha * pooled
            queries = self.query(patient_representations)
            query = queries[-1:]
        else:
            queries = self.query(patient_representations)
            query = queries[-1:]

        if self.use_mpnn:
            # 基础：可学习嵌入（131 个药物，完整覆盖，含无 SMILES 的药物）
            drug_memory = self.drug_embedding(torch.arange(med_num).to(self.device))
            # MPNN 结构先验（可训练，动态计算）叠加到对应位置
            mpnn_emb = self.mpn(self.MPNN_molecule_Set)  # [n_molecules, emb_dim]
            mpnn_emb = torch.mm(self.average_projection, mpnn_emb)  # [med_num, emb_dim]
            mpnn_emb = F.normalize(mpnn_emb, p=2, dim=-1)
            n_mpnn = mpnn_emb.shape[0]
            drug_memory[:n_mpnn] = drug_memory[:n_mpnn] + mpnn_emb
            # 分子相似度聚合（方向1：用分子结构建模药物交互，相似药物互相增强）
            if self.use_mol_agg:
                mol_sim = torch.mm(mpnn_emb, mpnn_emb.t())  # [n_mol, n_mol]
                mol_sim = torch.softmax(mol_sim / 0.1, dim=-1)
                aggregated = torch.mm(mol_sim, drug_memory[:n_mpnn])
                enhanced = drug_memory[:n_mpnn] + self.mol_agg_weight * aggregated
                drug_memory = torch.cat([enhanced, drug_memory[n_mpnn:]], dim=0)
        else:
            drug_memory = self.drug_embedding(torch.arange(med_num).to(self.device))
        drug_memory = torch.nan_to_num(drug_memory)

        if not self.use_llm and not self.use_transformer:
            drug_memory = F.normalize(drug_memory, p=2, dim=-1)

        combined = drug_memory
        if self.use_llm:
            llm_emb_proj = self.llm_proj(self.drug_llm_emb)
            llm_emb_proj = torch.nan_to_num(llm_emb_proj)
            combined = drug_memory + self.llm_fuse_weight * llm_emb_proj

        if self.use_transformer:
            combined = combined.unsqueeze(0)
            drug_memory = self.transformer_encoder(combined).squeeze(0)
            drug_memory = torch.nan_to_num(drug_memory)
        else:
            drug_memory = combined

        key_weights = torch.sigmoid(torch.mm(query, drug_memory.t()))
        fact1 = torch.mm(key_weights, drug_memory)
        fact1 = torch.nan_to_num(fact1)

        result = self.output(torch.cat([query, fact1], dim=-1))
        result = torch.nan_to_num(result)

        if self.use_interact_head:
            # 患者–药物交互打分：MLP([h, d_j, h⊙d_j])，末层零初始化 → 初始输出为 0（等价主干）
            d_mem = drug_memory[:med_num]  # [M, E]
            h_exp = query.expand(med_num, -1)  # [M, E]
            feat = torch.cat([h_exp, d_mem, h_exp * d_mem], dim=-1)  # [M, 3E]
            inter = self.interact_mlp(feat).squeeze(-1)  # [M]
            result = result + inter.unsqueeze(0)
            result = torch.nan_to_num(result)

        if self.use_set_gen:
            logits = result.squeeze(0)  # [med_num]
            prob = torch.sigmoid(logits)
            conflict = torch.mm(self.tensor_ddi_adj[:med_num, :med_num], prob.unsqueeze(1)).squeeze(1)
            result = logits.unsqueeze(0) - self.ddi_gen_weight * conflict.unsqueeze(0)
            result = torch.nan_to_num(result)

        if self.dm_cond_matrix is not None:
            last_dx = input[-1][0]
            if len(last_dx) > 0:
                prior = self.dm_cond_matrix[last_dx].sum(0)
                prior = prior / (prior.max() + 1e-8)
                result = result + self.prior_alpha * prior.unsqueeze(0)

        if self.reuse_alpha is not None:
            history_prior = torch.zeros(med_num, device=self.device)
            for adm in input[:-1]:
                for med in adm[2]:
                    if 0 <= med < med_num:
                        history_prior[med] += 1.0
            if history_prior.sum() > 0:
                history_prior = history_prior / history_prior.sum()
                result = result + self.reuse_alpha * history_prior.unsqueeze(0)

        if self.copy_gate is not None:
            history_meds = set()
            for adm in input[:-1]:
                for med in adm[2]:
                    if 0 <= med < med_num:
                        history_meds.add(med)
            if history_meds:
                hist_ids = sorted(history_meds)
                hist_emb = drug_memory[hist_ids]
                copy_score = torch.sigmoid(torch.mm(query, hist_emb.t()))
                copy_logits = torch.zeros(med_num, device=self.device)
                for i, mid in enumerate(hist_ids):
                    copy_logits[mid] = copy_score[0, i]
                result = result + self.copy_gate * copy_logits.unsqueeze(0)

        if self.prev_copy_gamma is not None and len(input) >= 2:
            if self.copy_mode == 'cond':
                prev_meds = input[-2][2]
                if len(prev_meds) > 0:
                    prev_vec = torch.zeros(med_num, device=self.device)
                    for mid in prev_meds:
                        if 0 <= int(mid) < med_num:
                            prev_vec[int(mid)] = 1.0
                    gamma_t = self.prev_copy_gamma + torch.sum(self.prev_copy_w * query)
                    result = result + gamma_t * prev_vec.unsqueeze(0)
            elif self.copy_mode in ('scalar', 'perdrug'):
                prev_meds = input[-2][2]
                if len(prev_meds) > 0:
                    prev_vec = torch.zeros(med_num, device=self.device)
                    for mid in prev_meds:
                        if 0 <= int(mid) < med_num:
                            prev_vec[int(mid)] = 1.0
                    result = result + self.prev_copy_gamma * prev_vec.unsqueeze(0)
            else:
                for k in range(2):
                    if len(input) >= 2 + k:
                        prev_meds = input[-2 - k][2]
                        if len(prev_meds) > 0:
                            prev_vec = torch.zeros(med_num, device=self.device)
                            for mid in prev_meds:
                                if 0 <= int(mid) < med_num:
                                    prev_vec[int(mid)] = 1.0
                            g = self.prev_copy_gamma[k]
                            result = result + g * prev_vec.unsqueeze(0)

        neg_pred_prob = torch.sigmoid(result)
        neg_pred_prob = neg_pred_prob.t() * neg_pred_prob
        batch_neg = 0.0005 * neg_pred_prob.mul(self.tensor_ddi_adj[:med_num, :med_num]).sum()
        if self.use_ddi_personal:
            ddi_tol = 0.5 + torch.sigmoid(self.ddi_tol_head(query))
            batch_neg = batch_neg * ddi_tol.squeeze()

        return result, batch_neg

    def init_weights(self):
        initrange = 0.1
        for item in self.embeddings:
            item.weight.data.uniform_(-initrange, initrange)
        if hasattr(self, 'llm_proj'):
            self.llm_proj.weight.data.uniform_(-initrange, initrange)
            self.llm_proj.bias.data.uniform_(-initrange, initrange)
