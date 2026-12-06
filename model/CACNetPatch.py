"""
CACNetPatch: Patch化 + 趋势分解 + 跨变量注意力
- 时间序列切patch(patch_len=4)，每patch线性投影到d_model
- 跨变量注意力在每个patch位置共享权重（参数共享，参数大减）
- 可学习patch位置编码
- 趋势分支、逐变量门控融合保持不变
"""
import torch
import torch.nn as nn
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
        self.patch_len = getattr(configs, 'patch_len', 4)
        self.n_patch = self.seq_len // self.patch_len
        d_model = configs.d_model

        kernel = getattr(configs, 'moving_avg', 25)
        self.decomp = series_decomp(kernel)
        # 趋势分支不变
        self.trend_proj = nn.Linear(configs.seq_len, configs.pred_len)

        # Patch embedding: 每个patch线性投影
        self.patch_embed = nn.Linear(self.patch_len, d_model)
        # 可学习patch位置编码
        self.patch_pos = nn.Parameter(torch.randn(1, 1, self.n_patch, d_model) * 0.02)
        self.embed_dropout = nn.Dropout(configs.dropout)

        # 跨变量注意力（权重在所有patch位置共享）
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), d_model, configs.n_heads),
                    d_model, configs.d_ff,
                    dropout=configs.dropout, activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model)
        )

        # 输出头：flatten所有patch表示后映射到预测长度
        self.head = nn.Linear(self.n_patch * d_model, self.pred_len)
        # 逐变量门控
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)

        # 趋势：时间维线性外推
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)

        # 季节：尺度归一化
        sn = seasonal / std_x  # (B, L, N)
        P, nP = self.patch_len, self.n_patch

        # 切patch: (B, N, n_patch, P)
        x = sn.permute(0, 2, 1)  # (B, N, L)
        x = x.unfold(dimension=-1, size=P, step=P)  # (B, N, n_patch, P)
        x = self.patch_embed(x)  # (B, N, n_patch, D)
        x = x + self.patch_pos
        x = self.embed_dropout(x)

        # 跨变量注意力：patch位置并入batch，权重共享
        x = x.permute(0, 2, 1, 3).reshape(B * nP, N, -1)  # (B*n_patch, N, D)
        x, _ = self.encoder(x, attn_mask=None)
        x = x.reshape(B, nP, N, -1).permute(0, 2, 1, 3)  # (B, N, n_patch, D)

        # 输出
        x = x.reshape(B, N, nP * x.shape[-1])  # (B, N, n_patch*D)
        s_norm = self.head(x).permute(0, 2, 1)  # (B, pred_len, N)
        s_norm = s_norm[:, :, :N]
        s_out = s_norm * std_x

        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]
