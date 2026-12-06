"""
CACNetDelay: 风场时间延迟对齐
- 对风场(u10,v10)做因果1D卷积，让风特征包含过去12小时窗口
- 模拟风→浪的物理延迟（风先吹、浪后涨）
- 其余结构与CACNetTrend完全一致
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


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        kernel = getattr(configs, 'moving_avg', 25)
        self.decomp = series_decomp(kernel)
        # 风场延迟卷积：kernel=5 覆盖12h（3h采样），groups=2两个风变量各自独立
        self.wind_delay = nn.Conv1d(2, 2, kernel_size=5, padding=4, groups=2, bias=True)
        nn.init.zeros_(self.wind_delay.weight)
        with torch.no_grad():
            self.wind_delay.weight[:, 0, -1] = 1.0  # 初始等价于恒等（只取当前时刻）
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
        self.seasonal_projector = nn.Linear(configs.d_model, configs.pred_len)
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape
        # 风场延迟对齐（非inplace拼接，避免autograd报错）
        wind = x_enc[:, :, 5:7].permute(0, 2, 1)      # (B,2,L)
        wind_d = self.wind_delay(wind)[:, :, :L].permute(0, 2, 1)  # 因果截断
        x = torch.cat([x_enc[:, :, 0:5], wind_d, x_enc[:, :, 7:]], dim=2)

        std_x = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        sn = seasonal / std_x
        enc_out = self.enc_embedding(sn, x_mark_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out[:, -self.pred_len:, :]
