"""
CACNetDirectedReplace: 完全替换全变量self-attention为多专家有向跨要素融合
去掉通用Encoder，改用2层DirectedBlock
每层：3组cross-attention专家 + FFN + 残差norm
"""
import torch
import torch.nn as nn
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


class DirectedBlock(nn.Module):
    """单层多专家有向融合块
    3组cross-attention专家，分别建模风→浪、风→流、浪→流
    每个专家输出同时更新query侧和K/V侧特征（残差）
    """
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, activation='gelu'):
        super().__init__()
        self.wind_idx = [5, 6]
        self.wave_idx = [0, 1, 2, 7]
        self.current_idx = [3, 4]

        # E1: Wind→Wave
        self.e1_q = AttentionLayer(
            FullAttention(False, factor=3, attention_dropout=dropout, output_attention=False),
            d_model, n_heads)
        # E2: Wind→Current
        self.e2_q = AttentionLayer(
            FullAttention(False, factor=3, attention_dropout=dropout, output_attention=False),
            d_model, n_heads)
        # E3: Wave→Current
        self.e3_q = AttentionLayer(
            FullAttention(False, factor=3, attention_dropout=dropout, output_attention=False),
            d_model, n_heads)

        # 可学习gate，初始0
        self.gate1 = nn.Parameter(torch.zeros(1))
        self.gate2 = nn.Parameter(torch.zeros(1))
        self.gate3 = nn.Parameter(torch.zeros(1))

        # LayerNorm
        self.norm_wind = nn.LayerNorm(d_model)
        self.norm_wave = nn.LayerNorm(d_model)
        self.norm_current = nn.LayerNorm(d_model)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation == 'gelu' else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm_ffn = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, N, D)
        B, N, D = x.shape
        wind = x[:, self.wind_idx, :]       # (B, 2, D)
        wave = x[:, self.wave_idx, :]       # (B, 4, D)
        current = x[:, self.current_idx, :] # (B, 2, D)

        # E1: Wind→Wave (Q=wind, K=V=wave)
        e1_out, _ = self.e1_q(wind, wave, wave, attn_mask=None)  # (B, 2, D)
        # E2: Wind→Current (Q=wind, K=V=current)
        e2_out, _ = self.e2_q(wind, current, current, attn_mask=None)  # (B, 2, D)
        # E3: Wave→Current (Q=wave, K=V=current)
        e3_out, _ = self.e3_q(wave, current, current, attn_mask=None)  # (B, 4, D)

        g1 = torch.sigmoid(self.gate1)
        g2 = torch.sigmoid(self.gate2)
        g3 = torch.sigmoid(self.gate3)

        # 风：E1和E2的query侧输出
        wind_new = self.norm_wind(wind + g1 * e1_out + g2 * e2_out)
        # 浪：E1的K/V侧（通过E3 query侧）
        wave_new = self.norm_wave(wave + g3 * e3_out)
        # 流：E2和E3的K/V侧（通过残差更新）
        current_new = self.norm_current(current + g2 * e2_out.mean(dim=1, keepdim=True).expand(-1, 2, -1)
                                        + g3 * e3_out.mean(dim=1, keepdim=True).expand(-1, 4, -1)[:, :2, :])

        # 拼回
        out = x.clone()
        out[:, self.wind_idx, :] = wind_new
        out[:, self.wave_idx, :] = wave_new
        out[:, self.current_idx, :] = current_new

        # FFN
        out = self.norm_ffn(out + self.dropout(self.ffn(out)))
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

        # 2层多专家有向融合块（替换原来的self-attention encoder）
        self.directed_layers = nn.ModuleList([
            DirectedBlock(configs.d_model, configs.n_heads, configs.d_ff,
                         configs.dropout, configs.activation)
            for _ in range(configs.e_layers)
        ])
        self.norm_out = nn.LayerNorm(configs.d_model)

        self.seasonal_projector = nn.Linear(configs.d_model, configs.pred_len)
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)

        sn = seasonal / std_x
        enc_out = self.enc_embedding(sn, x_mark_enc)

        # 多专家有向融合（替换self-attention）
        for layer in self.directed_layers:
            enc_out = layer(enc_out)
        enc_out = self.norm_out(enc_out)

        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]
