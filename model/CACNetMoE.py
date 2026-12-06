"""
CACNetMoE: 把encoder自注意力换成MoE（混合专家）
- 每层: gate网络路由每个变量token到top-k个专家
- 每个专家内部是一个完整 EncoderLayer(self-attention + FFN)
- 各专家输出按gate权重加权聚合
- 风/浪/流不再写死分组，由模型自己学路由
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted


class moving_avg(nn.Module):
    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)
    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class series_decomp(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)
    def forward(self, x):
        return x - self.moving_avg(x), self.moving_avg(x)


class MoEEncoderLayer(nn.Module):
    """一层MoE: E个独立EncoderLayer专家 + gate路由"""
    def __init__(self, d_model, n_heads, d_ff, n_experts, top_k, dropout, activation, factor=3):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.experts = nn.ModuleList([
            EncoderLayer(
                AttentionLayer(
                    FullAttention(False, factor, attention_dropout=dropout,
                                  output_attention=False), d_model, n_heads),
                d_model, d_ff, dropout=dropout, activation=activation
            ) for _ in range(n_experts)
        ])
        self.gate = nn.Linear(d_model, n_experts)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        B, L, D = x.shape
        # gate路由
        gate_logits = self.gate(x)                      # (B, L, E)
        weights, sel = torch.topk(gate_logits, self.top_k, dim=-1)  # (B,L,k)
        weights = F.softmax(weights, dim=-1)
        # 每个专家跑完整序列（保持attention上下文完整）
        out = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            e_out, _ = expert(x, attn_mask=attn_mask)   # (B,L,D)
            # 该专家被选中的位置权重
            mask = (sel == i)                           # (B,L,k)
            w = (weights * mask).sum(dim=-1, keepdim=True)  # (B,L,1)
            out = out + w * e_out
        return self.norm(out), None


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        kernel = getattr(configs, 'moving_avg', 25)
        self.decomp = series_decomp(kernel)
        self.trend_proj = nn.Linear(configs.seq_len, configs.pred_len)
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model,
                                                    configs.embed, configs.freq, configs.dropout)
        # MoE层：2层，每层4个专家，top-2
        self.moe_layers = nn.ModuleList([
            MoEEncoderLayer(configs.d_model, configs.n_heads, configs.d_ff,
                            n_experts=4, top_k=2,
                            dropout=configs.dropout, activation=configs.activation,
                            factor=configs.factor)
            for _ in range(configs.e_layers)
        ])
        self.seasonal_projector = nn.Linear(configs.d_model, configs.pred_len)
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        sn = seasonal / std_x
        enc_out = self.enc_embedding(sn, x_mark_enc)
        for layer in self.moe_layers:
            enc_out, _ = layer(enc_out, attn_mask=None)
        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out[:, -self.pred_len:, :]
