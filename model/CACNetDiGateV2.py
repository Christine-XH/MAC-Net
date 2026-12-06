"""
CACNetDiGateV2: 有向跨要素融合（方向修正版）
- 之前版本方向反了：Q=风,K/V=浪 → 风看浪
- 正确方向：Q=浪/流(被预测目标), K/V=风(驱动源) → 浪流从风取信息
- 在encoder每一层self-attention后插入有向cross-attention，残差门控初始0
专家:
  A: Q=浪[0,1,2,7], K/V=风[5,6]  (浪从风取)
  B: Q=流[3,4],      K/V=风[5,6]  (流从风取)
  C: Q=流[3,4],      K/V=浪[0,1,2,7] (流从浪取)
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
        moving_mean = self.moving_avg(x)
        return x - moving_mean, moving_mean


class DirectedCrossLayer(nn.Module):
    """一组有向cross-attention: Q=tgt(被更新), K/V=src(信息源)"""
    def __init__(self, d_model, n_heads, tgt_idx, src_idx, dropout=0.1):
        super().__init__()
        self.tgt_idx = tgt_idx
        self.src_idx = src_idx
        self.attn = AttentionLayer(
            FullAttention(False, factor=3, attention_dropout=dropout, output_attention=False),
            d_model, n_heads
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # x: (B, N, D)
        tgt = x[:, self.tgt_idx, :]  # (B, n_tgt, D)
        src = x[:, self.src_idx, :]  # (B, n_src, D)
        out, _ = self.attn(tgt, src, src, attn_mask=None)
        out = self.dropout(out)
        g = torch.sigmoid(self.gate)
        tgt_new = self.norm(tgt + g * out)
        x_out = x.clone()
        x_out[:, self.tgt_idx, :] = tgt_new
        return x_out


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
        # 手动构建encoder层，每层后接有向融合
        self.layers = nn.ModuleList([
            EncoderLayer(
                AttentionLayer(
                    FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                  output_attention=False), configs.d_model, configs.n_heads),
                configs.d_model, configs.d_ff,
                dropout=configs.dropout, activation=configs.activation
            ) for _ in range(configs.e_layers)
        ])
        self.norm = nn.LayerNorm(configs.d_model)

        # 有向融合层（每层一组）
        self.wave_idx = [0, 1, 2, 7]
        self.cur_idx = [3, 4]
        self.wind_idx = [5, 6]
        self.directed_layers = nn.ModuleList([
            nn.ModuleDict({
                'wave_from_wind': DirectedCrossLayer(configs.d_model, configs.n_heads,
                                                    self.wave_idx, self.wind_idx, configs.dropout),
                'cur_from_wind': DirectedCrossLayer(configs.d_model, configs.n_heads,
                                                    self.cur_idx, self.wind_idx, configs.dropout),
                'cur_from_wave': DirectedCrossLayer(configs.d_model, configs.n_heads,
                                                    self.cur_idx, self.wave_idx, configs.dropout),
            }) for _ in range(configs.e_layers)
        ])

        self.seasonal_projector = nn.Linear(configs.d_model, configs.pred_len)
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)

        sn = seasonal / std_x
        enc_out = self.enc_embedding(sn, x_mark_enc)

        # 手动跑encoder层，每层self-attn后做有向融合
        for layer, dl in zip(self.layers, self.directed_layers):
            enc_out, _ = layer(enc_out, attn_mask=None)
            enc_out = dl['wave_from_wind'](enc_out)
            enc_out = dl['cur_from_wind'](enc_out)
            enc_out = dl['cur_from_wave'](enc_out)
        enc_out = self.norm(enc_out)

        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]
