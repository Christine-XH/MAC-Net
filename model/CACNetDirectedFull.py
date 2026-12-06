"""
CACNetDirectedFull: 多专家有向跨要素融合
3组cross-attention专家：风→浪、风→流、浪→流
保留原有self-attention作为基础，专家输出通过可学习gate注入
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


class DirectedExpert(nn.Module):
    """单组有向cross-attention专家
    source_idx: query侧变量索引（源）
    target_idx: key/value侧变量索引（目标）
    """
    def __init__(self, d_model, n_heads, source_idx, target_idx, dropout=0.1):
        super().__init__()
        self.source_idx = source_idx
        self.target_idx = target_idx
        self.attn = AttentionLayer(
            FullAttention(False, factor=3, attention_dropout=dropout, output_attention=False),
            d_model, n_heads
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, N, D)
        B, N, D = x.shape
        src = x[:, self.source_idx, :]   # (B, n_src, D)
        tgt = x[:, self.target_idx, :]   # (B, n_tgt, D)
        # cross attention: Q=src, K=V=tgt
        out, _ = self.attn(src, tgt, tgt, attn_mask=None)  # (B, n_src, D)
        out = self.dropout(out)
        # 残差+norm（只对source侧）
        src_out = self.norm(src + out)
        return src_out  # (B, n_src, D)


class MultiExpertFusion(nn.Module):
    """3组有向专家融合
    风: [5,6]  浪: [0,1,2,7]  流: [3,4]
    E1: Wind→Wave (Q=风, K/V=浪)
    E2: Wind→Current (Q=风, K/V=流)
    E3: Wave→Current (Q=浪, K/V=流)
    """
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.wind_idx = [5, 6]
        self.wave_idx = [0, 1, 2, 7]
        self.current_idx = [3, 4]

        self.e1 = DirectedExpert(d_model, n_heads, self.wind_idx, self.wave_idx, dropout)
        self.e2 = DirectedExpert(d_model, n_heads, self.wind_idx, self.current_idx, dropout)
        self.e3 = DirectedExpert(d_model, n_heads, self.wave_idx, self.current_idx, dropout)

        # 可学习gate，初始0（不注入）
        self.gate1 = nn.Parameter(torch.zeros(1))  # Wind→Wave
        self.gate2 = nn.Parameter(torch.zeros(1))  # Wind→Current
        self.gate3 = nn.Parameter(torch.zeros(1))  # Wave→Current

    def forward(self, x):
        # x: (B, N, D)，经过self-attention后的特征
        B, N, D = x.shape
        out = x.clone()

        # 专家输出（source侧更新）
        e1_out = self.e1(x)  # (B, 2, D) 风侧
        e2_out = self.e2(x)  # (B, 2, D) 风侧
        e3_out = self.e3(x)  # (B, 4, D) 浪侧

        g1 = torch.sigmoid(self.gate1)
        g2 = torch.sigmoid(self.gate2)
        g3 = torch.sigmoid(self.gate3)

        # 风token：E1和E2的query侧输出都作用在风上
        out[:, self.wind_idx, :] += g1 * e1_out + g2 * e2_out
        # 浪token：E3的query侧输出作用在浪上
        out[:, self.wave_idx, :] += g3 * e3_out
        # 流token：K/V侧不直接改，通过下一层self-attention间接获得

        return out


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        kernel = getattr(configs, 'moving_avg', 25)
        self.decomp = series_decomp(kernel)
        self.trend_proj = nn.Linear(configs.seq_len, configs.pred_len)

        # 季节分支：inverted embedding + self-attention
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

        # 多专家有向融合层（在encoder后）
        self.expert_fusion = MultiExpertFusion(
            configs.d_model, configs.n_heads, configs.dropout
        )

        self.seasonal_projector = nn.Linear(configs.d_model, configs.pred_len)
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)

        sn = seasonal / std_x
        enc_out = self.enc_embedding(sn, x_mark_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        # 多专家有向跨要素融合
        enc_out = self.expert_fusion(enc_out)

        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]
