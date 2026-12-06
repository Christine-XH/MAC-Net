import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt


class DirectedGate(nn.Module):
    """有向门控：可学习非对称矩阵 G∈R^{G×G}，G[i,j]控制组i→组j信息流强度"""

    def __init__(self, num_groups, allowed_directions=None):
        super().__init__()
        self.num_groups = num_groups
        if allowed_directions is None:
            allowed_directions = [(i, j) for i in range(num_groups) for j in range(num_groups) if i < j]
        self.allowed_directions = allowed_directions
        self.gate_logits = nn.ParameterDict()
        for (i, j) in allowed_directions:
            self.gate_logits[f"{i}->{j}"] = nn.Parameter(torch.tensor(0.0))

    def forward(self):
        device = next(self.parameters()).device
        G = torch.zeros(self.num_groups, self.num_groups, device=device)
        for i in range(self.num_groups):
            G[i, i] = 1.0
        for (i, j) in self.allowed_directions:
            G[i, j] = torch.sigmoid(self.gate_logits[f"{i}->{j}"])
        return G


class CrossElementAttention(nn.Module):
    """有向跨要素注意力：Q来自目标组，K/V来自源组"""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        d_k = d_model // n_heads
        self.d_k = d_k
        self.W_Q = nn.Linear(d_model, d_k * n_heads)
        self.W_K = nn.Linear(d_model, d_k * n_heads)
        self.W_V = nn.Linear(d_model, d_k * n_heads)
        self.W_O = nn.Linear(d_k * n_heads, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = 1.0 / sqrt(d_k)

    def forward(self, target, source):
        B, N_t, _ = target.shape
        N_s = source.shape[1]
        H = self.n_heads
        Q = self.W_Q(target).view(B, N_t, H, -1).transpose(1, 2)
        K = self.W_K(source).view(B, N_s, H, -1).transpose(1, 2)
        V = self.W_V(source).view(B, N_s, H, -1).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = self.dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, N_t, -1)
        return self.W_O(out)


class MoE_CrossFusion(nn.Module):
    """多专家跨要素融合：对一有向方向(src→tgt)用多专家cross-attention，门控路由"""

    def __init__(self, d_model, n_heads, num_experts, dropout=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            CrossElementAttention(d_model, n_heads, dropout)
            for _ in range(num_experts)
        ])
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_experts)
        )

    def forward(self, target, source):
        gate_logits = self.gate(target)
        gate_weights = F.softmax(gate_logits, dim=-1)
        expert_outs = torch.stack([expert(target, source) for expert in self.experts], dim=-1)
        w = gate_weights.unsqueeze(2)
        out = (expert_outs * w).sum(dim=-1)
        avg_gate = gate_weights.mean(dim=(0, 1))
        aux_loss = self.num_experts * (avg_gate * avg_gate).sum()
        return out, aux_loss


class IntraGroupAttention(nn.Module):
    """组内自注意力"""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.attn = CrossElementAttention(d_model, n_heads, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.attn(x, x)
        return self.norm(x + self.dropout(out))


class DirectedMoE_EncoderLayer(nn.Module):
    """有向多专家编码层：组内自注意力 → 组间有向多专家跨注意力 → FFN"""

    def __init__(self, d_model, n_heads, d_ff, num_groups, var_group_sizes,
                 num_experts, dropout=0.1, activation="gelu"):
        super().__init__()
        self.num_groups = num_groups
        self.var_group_sizes = var_group_sizes
        self.intra_attns = nn.ModuleList([
            IntraGroupAttention(d_model, n_heads, dropout)
            for _ in range(num_groups)
        ])
        self.directed_gate = DirectedGate(num_groups)
        self.allowed_directions = [(i, j) for i in range(num_groups) for j in range(num_groups) if i < j]
        self.cross_fusions = nn.ModuleDict()
        for (i, j) in self.allowed_directions:
            self.cross_fusions[f"{i}->{j}"] = MoE_CrossFusion(
                d_model, n_heads, num_experts, dropout
            )
        act = nn.GELU() if activation == "gelu" else nn.ReLU()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), act, nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, D = x.shape
        aux_loss = 0.0
        groups = []
        idx = 0
        for sz in self.var_group_sizes:
            groups.append(x[:, idx:idx + sz, :])
            idx += sz

        intra_outs = [self.intra_attns[g](groups[g]) for g in range(self.num_groups)]

        G = self.directed_gate()
        cross_outs = [torch.zeros_like(g) for g in groups]
        for (i, j) in self.allowed_directions:
            gate_val = G[i, j]
            if gate_val.item() < 1e-6:
                continue
            cross_out, aux = self.cross_fusions[f"{i}->{j}"](intra_outs[j], intra_outs[i])
            cross_outs[j] = cross_outs[j] + gate_val * cross_out
            aux_loss = aux_loss + aux

        merged = [intra_outs[g] + cross_outs[g] for g in range(self.num_groups)]
        x_new = torch.cat(merged, dim=1)
        x_new = self.norm1(x_new)
        x_new = self.norm2(x_new + self.dropout(self.ffn(x_new)))
        return x_new, aux_loss


class DirectedMoE_Encoder(nn.Module):
    """多层有向多专家编码器"""

    def __init__(self, d_model, n_heads, d_ff, e_layers, num_groups,
                 var_group_sizes, num_experts, dropout=0.1, activation="gelu"):
        super().__init__()
        self.layers = nn.ModuleList([
            DirectedMoE_EncoderLayer(
                d_model, n_heads, d_ff, num_groups, var_group_sizes,
                num_experts, dropout, activation
            )
            for _ in range(e_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        aux_loss = 0.0
        for layer in self.layers:
            x, aux = layer(x)
            aux_loss = aux_loss + aux
        x = self.norm(x)
        return x, aux_loss