# -*- coding: utf-8 -*-
"""w/o个性化预测：去掉逐变量gate，用统一alpha"""
import torch
import torch.nn as nn
from layers.Embed import DataEmbedding_inverted
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer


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
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class CondFusion(nn.Module):
    def __init__(self, d_model, n_wind=2, n_target=6):
        super().__init__()
        self.n_wind = n_wind
        self.n_target = n_target
        self.gamma = nn.Linear(d_model, d_model)
        self.beta = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(d_model, d_model)

    def forward(self, x):
        wind = x[:, :self.n_wind, :].mean(dim=1, keepdim=True)
        gamma = self.gamma(wind)
        beta = self.beta(wind)
        g = torch.sigmoid(self.gate(wind))
        targets = x[:, self.n_wind:, :] * (1 + g * gamma) + g * beta
        return torch.cat([x[:, :self.n_wind, :], targets], dim=1)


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
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model, configs.d_ff,
                    dropout=configs.dropout, activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.fusion = CondFusion(configs.d_model)
        self.seasonal_projector = nn.Linear(configs.d_model, configs.pred_len)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        sn = seasonal / std_x
        enc_out = self.enc_embedding(sn, x_mark_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        enc_out = self.fusion(enc_out)
        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.alpha)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out[:, -self.pred_len:, :]
