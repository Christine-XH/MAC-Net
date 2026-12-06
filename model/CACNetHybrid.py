"""
CACNetHybrid: iTransformer跨变量注意力 + DLinear式线性预测头
- inverted embedding + encoder做跨变量去噪
- 但encoder输出back-proj回时间维(B,N,L)，残差加回原始季节
- 最终逐变量Linear(L→pred)，和DLinear一样稳定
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


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        kernel = getattr(configs, 'moving_avg', 25)
        self.decomp = series_decomp(kernel)

        # 趋势：逐变量线性
        self.trend_fc = nn.Linear(configs.seq_len, configs.pred_len)

        # 季节：inverted encoder做跨变量去噪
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
        # back-proj: encoder输出(D)映射回时间维(L)
        self.back_proj = nn.Linear(configs.d_model, configs.seq_len)
        # 季节预测头：逐变量线性 L→pred
        self.season_fc = nn.Linear(configs.seq_len, configs.pred_len)
        # 门控
        self.gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)

        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_fc(trend.permute(0, 2, 1)).permute(0, 2, 1)

        # 季节：归一化
        sn = seasonal / std_x  # (B, L, N)

        # 跨变量去噪
        enc_out = self.enc_embedding(sn, x_mark_enc)  # (B, N+mark, D)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)  # (B, N+mark, D)
        enc_out = enc_out[:, :N, :]  # 只保留变量token，丢掉时间特征token
        corrected = self.back_proj(enc_out)  # (B, N, L)

        # 残差：encoder修正 + 原始季节
        corrected = corrected + sn.permute(0, 2, 1)  # (B, N, L)

        # 线性外推
        season_out = self.season_fc(corrected).permute(0, 2, 1)  # (B, pred, N)
        season_out = season_out * std_x

        g = torch.sigmoid(self.gate).pow(2).view(1, 1, N)
        dec_out = g * trend_out + (1 - g) * season_out
        return dec_out[:, -self.pred_len:, :]
