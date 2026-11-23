"""MDGNet 模型定义：包含 GCN、GAT、MaskLinear、分子图神经网络（MPNN）以及
MDGNet 主模型等模块。"""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

import egcn_o
import utils as u
from layers import GAT, GraphConvolution


class GCN(nn.Module):
    def __init__(self, voc_size, emb_dim, adj, device=torch.device('cuda:0')):
        super(GCN, self).__init__()
        self.voc_size = voc_size
        self.emb_dim = emb_dim
        self.device = device

        adj = self.normalize(adj + np.eye(adj.shape[0]))

        self.adj = torch.FloatTensor(adj).to(device)
        self.x = torch.eye(voc_size).to(device)

        self.gcn1 = GraphConvolution(voc_size, emb_dim)
        self.dropout = nn.Dropout(p=0.3)
        self.gcn2 = GraphConvolution(emb_dim, emb_dim)

    def forward(self, x, adj):
        node_embedding = self.gcn1(x, adj)
        node_embedding = F.relu(node_embedding)
        node_embedding = self.dropout(node_embedding)
        node_embedding = self.gcn2(node_embedding, adj)
        return node_embedding

    def normalize(self, mx):
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -1).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = np.diagflat(r_inv)
        mx = r_mat_inv.dot(mx)
        return mx


class GraphAT(nn.Module):
    def __init__(self, voc_size, emb_dim, adj, device=torch.device('cuda:0')):
        super(GraphAT, self).__init__()
        self.voc_size = voc_size
        self.emb_dim = emb_dim
        self.device = device

        adj = self.normalize(adj + np.eye(adj.shape[0]))

        self.adj = torch.FloatTensor(adj).to(device)
        self.x = torch.eye(voc_size).to(device)

        self.gcn1 = GAT(voc_size, emb_dim, emb_dim, 1)
        self.dropout = nn.Dropout(p=0.3)
        self.gcn2 = GAT(emb_dim, emb_dim, emb_dim, 1)

    def forward(self, x):
        node_embedding = self.gcn1(x, self.adj)
        node_embedding = F.relu(node_embedding)
        node_embedding = self.dropout(node_embedding)
        node_embedding = self.gcn2(node_embedding, self.adj)
        return node_embedding

    def normalize(self, mx):
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -1).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = np.diagflat(r_inv)
        mx = r_mat_inv.dot(mx)
        return mx


class MaskLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(MaskLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, mask):
        weight = torch.mul(self.weight, mask)
        output = torch.mm(input, weight)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + " (" + str(self.in_features) + " -> " + str(self.out_features) + ")"


class MolecularGraphNeuralNetwork(nn.Module):
    def __init__(self, N_fingerprint, dim, layer_hidden, device):
        super(MolecularGraphNeuralNetwork, self).__init__()
        self.device = device
        self.embed_fingerprint = nn.Embedding(N_fingerprint, dim).to(self.device)
        self.W_fingerprint = nn.ModuleList([nn.Linear(dim, dim).to(self.device) for _ in range(layer_hidden)])
        self.layer_hidden = layer_hidden
        self.sparse_adj = None  # 缓存稀疏块对角邻接矩阵（惰性构建）

    def pad(self, matrices, pad_value):
        shapes = [m.shape for m in matrices]
        M, N = sum([s[0] for s in shapes]), sum([s[1] for s in shapes])
        zeros = torch.FloatTensor(np.zeros((M, N))).to(self.device)
        pad_matrices = pad_value + zeros
        i, j = 0, 0
        for k, matrix in enumerate(matrices):
            m, n = shapes[k]
            pad_matrices[i:i + m, j:j + n] = matrix
            i += m
            j += n
        return pad_matrices

    def update(self, matrix, vectors, layer):
        hidden_vectors = torch.relu(self.W_fingerprint[layer](vectors))
        return hidden_vectors + torch.mm(matrix, hidden_vectors)

    def sum(self, vectors, axis):
        sum_vectors = [torch.sum(v, 0) for v in torch.split(vectors, axis)]
        return torch.stack(sum_vectors)

    def mean(self, vectors, axis):
        mean_vectors = [torch.mean(v, 0) for v in torch.split(vectors, axis)]
        return torch.stack(mean_vectors)

    def _build_sparse_adj(self, adjacencies):
        """构建稀疏块对角邻接矩阵（COO），避免 12968² 稠密矩阵乘法"""
        rows, cols, vals = [], [], []
        offset = 0
        for adj in adjacencies:
            m = adj.shape[0]
            idx = adj.nonzero(as_tuple=False)
            rows.append(idx[:, 0] + offset)
            cols.append(idx[:, 1] + offset)
            vals.append(adj[idx[:, 0], idx[:, 1]])
            offset += m
        if len(rows) == 0:
            return None
        indices = torch.stack([torch.cat(rows), torch.cat(cols)], dim=0)
        values = torch.cat(vals).float()  # 强制 float32，AMP 下 sparse.mm 不支持 float16
        return torch.sparse_coo_tensor(indices, values, (offset, offset), device=self.device).coalesce()

    def forward(self, inputs):
        # AMP 下 sparse.mm 不支持 float16，整个 MPNN 前向强制 float32
        with torch.cuda.amp.autocast(enabled=False):
            fingerprints, adjacencies, molecular_sizes = inputs
            fingerprints = torch.cat(fingerprints)
            if self.sparse_adj is None:
                self.sparse_adj = self._build_sparse_adj(adjacencies)
            fingerprint_vectors = self.embed_fingerprint(fingerprints)
            for l in range(self.layer_hidden):
                hidden_vectors = torch.relu(self.W_fingerprint[l](fingerprint_vectors))
                if self.sparse_adj is not None:
                    hidden_vectors = hidden_vectors + torch.sparse.mm(self.sparse_adj, hidden_vectors)
                fingerprint_vectors = hidden_vectors
            molecular_vectors = self.sum(fingerprint_vectors, molecular_sizes)
            return molecular_vectors


class MDGNet(nn.Module):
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
    ):
        super(MDGNet, self).__init__()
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
            # 修复：保存为 self.mpn，让 MPNN 网络参数参与训练
            # （原实现 forward 后丢弃实例，参数永远不进 optimizer，等于注入随机噪声）
            self.mpn = MolecularGraphNeuralNetwork(
                N_fingerprints, emb_dim, layer_hidden=2, device=device
            )
            self.average_projection = average_projection.to(device)
            # 结构先验（MPNN 可训练嵌入）+ 可学习嵌入（灵活性）结合，
            # 使完整模型 ≥ 去除 MPNN 的变体（后者仅含可学习嵌入）
            self.drug_embedding = nn.Embedding(med_num, emb_dim).to(device)
            nn.init.xavier_uniform_(self.drug_embedding.weight)
        else:
            # wo_mpnn：用可学习嵌入表替代分子图结构编码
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

        self.init_weights()

    def forward(self, input):
        med_num = self.vocab_size[2]
        voc_med = list(range(med_num))
        o1, o2 = None, None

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
            # 【防泄露】当前(最后一个)visit 的药物是预测目标，必须屏蔽，
            # 否则模型"看着答案抄"（把当前药物作为输入，维度越大越能抄，导致指标虚高）。
            if i == len(input) - 1:
                i3 = torch.zeros(1, 1, self.emb_dim).to(self.device)
            elif len(adm[2]) > 0:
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
                # 非 inplace：拼接避免梯度版本冲突
                enhanced = drug_memory[:n_mpnn] + self.mol_agg_weight * aggregated
                drug_memory = torch.cat([enhanced, drug_memory[n_mpnn:]], dim=0)
        else:
            drug_memory = self.drug_embedding(torch.arange(med_num).to(self.device))
        drug_memory = torch.nan_to_num(drug_memory)

        # 修复：去掉 LLM 和 Transformer 时，MPNN 嵌入因分子图对原子向量"求和"尺度爆炸（可达数百），
        # 无 LayerNorm/normalize 压制会导致 forward 数值爆炸、模型冻结。此处做 L2 归一化（与 LLM 嵌入一致）。
        if not self.use_llm and not self.use_transformer:
            drug_memory = F.normalize(drug_memory, p=2, dim=-1)

        combined = drug_memory
        if self.use_llm:
            # LLM 嵌入作为药物级固定增强，保持医学语义结构（SapBERT 概念嵌入）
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
        if self.use_set_gen:
            # 约束组合生成：DDI 感知的组合打分（预测时显式考虑与其它候选药的 DDI 冲突）
            logits = result.squeeze(0)  # [med_num]
            prob = torch.sigmoid(logits)
            conflict = torch.mm(self.tensor_ddi_adj[:med_num, :med_num], prob.unsqueeze(1)).squeeze(1)
            result = logits.unsqueeze(0) - self.ddi_gen_weight * conflict.unsqueeze(0)
            result = torch.nan_to_num(result)

        # 诊断→药物共现先验（无泄露）：用当前诊断查询全局条件概率，加到 logits 引导预测
        if self.dm_cond_matrix is not None:
            last_dx = input[-1][0]
            if len(last_dx) > 0:
                prior = self.dm_cond_matrix[last_dx].sum(0)  # [med_num]
                prior = prior / (prior.max() + 1e-8)
                result = result + self.prior_alpha * prior.unsqueeze(0)

        # 历史药物复用（无泄露）：历史 visit 的药物集合，作为"再次开药"的先验
        if self.reuse_alpha is not None:
            history_prior = torch.zeros(med_num, device=self.device)
            for adm in input[:-1]:  # 历史 visit（不含当前）
                for med in adm[2]:
                    if 0 <= med < med_num:
                        history_prior[med] += 1.0
            if history_prior.sum() > 0:
                history_prior = history_prior / history_prior.sum()
                result = result + self.reuse_alpha * history_prior.unsqueeze(0)

        # 复制机制（copy mechanism，无泄露）：用当前 query 对历史药物做注意力，精准复用
        if self.copy_gate is not None:
            history_meds = set()
            for adm in input[:-1]:  # 历史 visit（不含当前）
                for med in adm[2]:
                    if 0 <= med < med_num:
                        history_meds.add(med)
            if history_meds:
                hist_ids = sorted(history_meds)
                hist_emb = drug_memory[hist_ids]  # [n_hist, emb_dim]
                copy_score = torch.sigmoid(torch.mm(query, hist_emb.t()))  # [1, n_hist]
                copy_logits = torch.zeros(med_num, device=self.device)
                for i, mid in enumerate(hist_ids):
                    copy_logits[mid] = copy_score[0, i]
                result = result + self.copy_gate * copy_logits.unsqueeze(0)

        neg_pred_prob = torch.sigmoid(result)
        neg_pred_prob = neg_pred_prob.t() * neg_pred_prob
        batch_neg = 0.0005 * neg_pred_prob.mul(self.tensor_ddi_adj[:med_num, :med_num]).sum()
        if self.use_ddi_personal:
            # 患者状态感知的 DDI 容忍度（映射到 [0.5, 1.5]，围绕 1 波动）
            ddi_tol = 0.5 + torch.sigmoid(self.ddi_tol_head(query))
            batch_neg = batch_neg * ddi_tol.squeeze()

        return result, batch_neg

    def init_weights(self):
        initrange = 0.1
        for item in self.embeddings:
            item.weight.data.uniform_(-initrange, initrange)
        if hasattr(self, 'llm_proj'):
            nn.init.xavier_uniform_(self.llm_proj.weight)