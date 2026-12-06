"""
CACNetCondGateV2: CondGate改进版
- 每层encoder后都加CondFusion（不只是最后一层）
- gate MLP加深：Linear -> GELU -> Linear
- 调制公式：modulated = (1-gate)*tgt + gate*(tgt*(1+gamma) + beta)
  比原版更干净的残差门控
"""
import torch
import torch.nn as nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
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


class CondFusion(nn.Module):
    """风→浪/流 条件动态门控（加深版MLP）"""
    def __init__(self, d_model, n_wind=2, n_target=6):
        super().__init__()
        self.wind_idx = [5, 6]
        self.target_idx = [0, 1, 2, 3, 4, 7]
        hidden = d_model
        # 风状态 -> 门控（加深版）
        self.gate_mlp = nn.Sequential(
            nn.Linear(n_wind * d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_target)
        )
        self.gamma_mlp = nn.Sequential(
            nn.Linear(n_wind * d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_target * d_model)
        )
        self.beta_mlp = nn.Sequential(
            nn.Linear(n_wind * d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_target * d_model)
        )

    def forward(self, x):
        B, N, D = x.shape
        wind = x[:, self.wind_idx, :].reshape(B, -1)
        gate = torch.sigmoid(self.gate_mlp(wind)).unsqueeze(-1)  # (B,6,1)
        gamma = self.gamma_mlp(wind).reshape(B, 6, D)
        beta = self.beta_mlp(wind).reshape(B, 6, D)
        tgt = x[:, self.target_idx, :]
        # 残差门控：小风时保持tgt，大风时注入风场调制
        modulated = (1 - gate) * tgt + gate * (tgt * (1 + gamma) + beta)
        out = x.clone()
        out[:, self.target_idx, :] = modulated
        return out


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
        # 每层encoder后都加CondFusion
        self.encoders = nn.ModuleList([
            EncoderLayer(
                AttentionLayer(
                    FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                  output_attention=False), configs.d_model, configs.n_heads),
                configs.d_model, configs.d_ff,
                dropout=configs.dropout, activation=configs.activation
            ) for _ in range(configs.e_layers)
        ])
        self.fusions = nn.ModuleList([CondFusion(configs.d_model) for _ in range(configs.e_layers)])
        self.norm = nn.LayerNorm(configs.d_model)
        self.seasonal_projector = nn.Linear(configs.d_model, configs.pred_len)
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        sn = seasonal / std_x
        enc_out = self.enc_embedding(sn, x_mark_enc)
        for enc, fus in zip(self.encoders, self.fusions):
            enc_out, _ = enc(enc_out, attn_mask=None)
            enc_out = fus(enc_out)
        enc_out = self.norm(enc_out)
        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out[:, -self.pred_len:, :]
