"""
CACNetMoEDirected: 有向MoE
- 4个专家按物理方向预设分工（每个专家内部attention带不同方向mask）
  E1: 风→浪  （浪能看风；风不看浪/流；流全看）
  E2: 风→流  （流能看风；浪不看流；风不看浪/流）
  E3: 浪→流  （流能看浪；浪不看流；风不看浪/流）
  E4: 全混合  （标准self-attention，无方向约束）
- gate网络对每个变量token选top-2专家，加权聚合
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


class DirMask:
    """有向掩码，True=屏蔽"""
    def __init__(self, n_var, n_mark, B, device, mode):
        wind, wave, cur = [5, 6], [0, 1, 2, 7], [3, 4]
        L = n_var + n_mark
        m = torch.zeros(L, L, dtype=torch.bool)
        # 公共：风Q只看风（风不接收浪/流信息）
        for q in wind:
            for k in wave + cur:
                m[q, k] = True
        if mode == "E1":   # 风→浪：浪不看流
            for q in wave:
                for k in cur: m[q, k] = True
        elif mode == "E2": # 风→流：流不看浪，浪不看流
            for q in cur:
                for k in wave: m[q, k] = True
            for q in wave:
                for k in cur: m[q, k] = True
        elif mode == "E3": # 浪→流：浪不看流，流可看浪
            for q in wave:
                for k in cur: m[q, k] = True
        # E4: 无额外mask（全连接）
        self._mask = m.unsqueeze(0).unsqueeze(0).expand(B, 1, L, L).to(device)
    @property
    def mask(self):
        return self._mask


class DirectedMoELayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, n_experts, top_k, dropout, activation, factor, modes):
        super().__init__()
        self.top_k = top_k
        self.modes = modes  # ["E1","E2","E3","E4"]
        self.experts = nn.ModuleList([
            EncoderLayer(
                AttentionLayer(
                    FullAttention(True, factor, attention_dropout=dropout,
                                  output_attention=False), d_model, n_heads),
                d_model, d_ff, dropout=dropout, activation=activation
            ) for _ in range(n_experts)
        ])
        self.gate = nn.Linear(d_model, n_experts)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, n_var, n_mark):
        B, L, D = x.shape
        gate_logits = self.gate(x)
        weights, sel = torch.topk(gate_logits, self.top_k, dim=-1)
        weights = F.softmax(weights, dim=-1)
        out = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            amask = DirMask(n_var, n_mark, B, x.device, self.modes[i])
            e_out, _ = expert(x, attn_mask=amask)
            mask = (sel == i)
            w = (weights * mask).sum(dim=-1, keepdim=True)
            out = out + w * e_out
        return self.norm(out), None


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_var = configs.enc_in
        kernel = getattr(configs, 'moving_avg', 25)
        self.decomp = series_decomp(kernel)
        self.trend_proj = nn.Linear(configs.seq_len, configs.pred_len)
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model,
                                                    configs.embed, configs.freq, configs.dropout)
        modes = ["E1", "E2", "E3", "E4"]
        self.moe_layers = nn.ModuleList([
            DirectedMoELayer(configs.d_model, configs.n_heads, configs.d_ff,
                             n_experts=4, top_k=2,
                             dropout=configs.dropout, activation=configs.activation,
                             factor=configs.factor, modes=modes)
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
        n_mark = enc_out.shape[1] - self.n_var
        for layer in self.moe_layers:
            enc_out, _ = layer(enc_out, self.n_var, n_mark)
        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out[:, -self.pred_len:, :]
