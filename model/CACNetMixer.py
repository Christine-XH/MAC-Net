"""
CACNetMixer: 彻底重构——扔掉Transformer，用TSMixer式纯MLP
核心思路：小数据上Transformer参数量太大过拟合，换成参数小500倍的MLP
结构：
  趋势季节分解 → 趋势Linear外推
  季节分支：时间混合(per-var Linear L->pred) + 特征混合(per-step Linear N->N) 交替2层
  逐变量门控融合
"""
import torch
import torch.nn as nn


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


class TimeMix(nn.Module):
    """逐变量时间维混合: (B, L, N) -> (B, pred_len, N)"""
    def __init__(self, seq_len, pred_len, n_var, dropout=0.1):
        super().__init__()
        self.fc = nn.Linear(seq_len, pred_len)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(n_var)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, L, N)
        h = x.permute(0, 2, 1)       # (B, N, L)
        h = self.fc(h)               # (B, N, pred_len)
        h = self.act(h)
        h = h.permute(0, 2, 1)       # (B, pred_len, N)
        h = self.norm(h)
        return self.drop(h)


class FeatureMix(nn.Module):
    """逐时间步特征维混合: (B, T, N) -> (B, T, N)"""
    def __init__(self, n_var, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(n_var, n_var * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(n_var * 2, n_var)
        self.norm = nn.LayerNorm(n_var)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, N)
        h = self.fc1(x)
        h = self.act(h)
        h = self.fc2(h)
        h = self.drop(h)
        return self.norm(x + h)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        kernel = getattr(configs, 'moving_avg', 25)
        self.decomp = series_decomp(kernel)

        # 趋势分支：逐变量Linear
        self.trend_fc = nn.Linear(configs.seq_len, configs.pred_len)

        # 季节分支：时间混合+特征混合 交替
        self.tmix1 = TimeMix(configs.seq_len, configs.pred_len, configs.enc_in, configs.dropout)
        self.fmix1 = FeatureMix(configs.enc_in, configs.dropout)
        self.tmix2 = TimeMix(configs.pred_len, configs.pred_len, configs.enc_in, configs.dropout)
        self.fmix2 = FeatureMix(configs.enc_in, configs.dropout)

        # 逐变量门控
        self.gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)

        seasonal, trend = self.decomp(x_enc)

        # 趋势：逐变量线性
        trend_out = self.trend_fc(trend.permute(0, 2, 1)).permute(0, 2, 1)

        # 季节：归一化后 mixer
        sn = seasonal / std_x
        h = self.tmix1(sn)      # (B, pred, N)
        h = self.fmix1(h)
        h = self.tmix2(h)
        h = self.fmix2(h)
        season_out = h * std_x

        # 门控融合
        g = torch.sigmoid(self.gate).pow(2).view(1, 1, N)
        dec_out = g * trend_out + (1 - g) * season_out
        return dec_out[:, -self.pred_len:, :]
