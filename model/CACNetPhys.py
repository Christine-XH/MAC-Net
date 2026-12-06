"""
CACNetPhys: 加入物理先验时间特征
- 在x_mark_enc后额外拼接：半日潮相位sin/cos(12.42h周期)、季节sin/cos
- 模型结构不变
"""
import torch
import torch.nn as nn
import numpy as np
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


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_var = configs.enc_in
        kernel = getattr(configs, 'moving_avg', 25)
        self.decomp = series_decomp(kernel)
        self.trend_proj = nn.Linear(configs.seq_len, configs.pred_len)
        # 额外4个物理时间特征：半日潮sin/cos + 季节sin/cos
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model,
                                                    configs.embed, configs.freq, configs.dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.seasonal_projector = nn.Linear(configs.d_model, configs.pred_len)
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))
        # 半日潮周期12.42h
        self.tide_period = 12.42

    def _make_phys_marks(self, x_enc, x_mark_enc):
        """根据时间索引构造潮汐/季节相位，拼到x_mark_enc后面"""
        B, L, _ = x_mark_enc.shape
        # x_mark_enc最后一列是hour(0-23)，用它近似时间
        # 用batch内相对时间步
        device = x_enc.device
        # 半日潮：3h采样，周期=12.42/3=4.14步
        t = torch.arange(L, device=device, dtype=torch.float32)  # (L,)
        tide_phase = 2 * np.pi * t / (self.tide_period / 3.0)
        tide_sin = torch.sin(tide_phase).unsqueeze(0).unsqueeze(-1).expand(B, L, 1)
        tide_cos = torch.cos(tide_phase).unsqueeze(0).unsqueeze(-1).expand(B, L, 1)
        # 季节：用x_mark里的month（粗略），这里简化为全年正弦
        season_phase = 2 * np.pi * t / (365.25 * 8)  # 3h采样
        season_sin = torch.sin(season_phase).unsqueeze(0).unsqueeze(-1).expand(B, L, 1)
        season_cos = torch.cos(season_phase).unsqueeze(0).unsqueeze(-1).expand(B, L, 1)
        return torch.cat([x_mark_enc, tide_sin, tide_cos, season_sin, season_cos], dim=-1)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape
        # 拼物理时间特征
        x_mark_enc = self._make_phys_marks(x_enc, x_mark_enc)
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        sn = seasonal / std_x
        enc_out = self.enc_embedding(sn, x_mark_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out[:, -self.pred_len:, :]
