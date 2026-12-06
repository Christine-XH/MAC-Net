"""
CACNetDirected: 在CAC-Net基础上增加有向跨要素融合
风场(u10,v10) -> 浪(VTM02,VMDR,VHM0) + 流(uo,vo) 的有向注入
浪/流不反向调制风，避免因果倒置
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


class DirectedCrossFusion(nn.Module):
    """风->浪/流 有向跨要素融合
    wind_idx: 风场变量在N维上的索引
    target_idx: 被调制变量(浪+流)在N维上的索引
    """
    def __init__(self, d_model, wind_idx, target_idx, n_wind=2, n_target=5):
        super().__init__()
        self.wind_idx = wind_idx
        self.target_idx = target_idx
        # 风场特征 -> 调制向量（gamma scale + beta shift）
        self.wind_proj = nn.Linear(n_wind * d_model, d_model * 2)
        # 门控：控制注入强度，初始0（不注入）
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # x: (B, N, D)
        B, N, D = x.shape
        wind_feat = x[:, self.wind_idx, :].reshape(B, -1)  # (B, n_wind*D)
        gamma_beta = self.wind_proj(wind_feat)  # (B, 2*D)
        gamma, beta = gamma_beta.chunk(2, dim=-1)  # 各(B, D)
        gamma = gamma.unsqueeze(1)  # (B, 1, D)
        beta = beta.unsqueeze(1)    # (B, 1, D)
        g = torch.sigmoid(self.gate)  # 标量
        # 只调制target_idx
        target_feat = x[:, self.target_idx, :]  # (B, n_target, D)
        modulated = target_feat * (1 + g * gamma) + g * beta
        x_out = x.clone()
        x_out[:, self.target_idx, :] = modulated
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
        # 变量索引：VTM02=0, VMDR_sin=1, VMDR_cos=2, uo=3, vo=4, u10=5, v10=6, VHM0=7
        # 风: [5,6]  浪: [0,1,2,7]  流: [3,4]  被调制=浪+流=[0,1,2,3,4,7]
        self.directed_fusion = DirectedCrossFusion(
            configs.d_model,
            wind_idx=[5, 6],
            target_idx=[0, 1, 2, 3, 4, 7],
            n_wind=2, n_target=6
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
        # 有向跨要素融合：风->浪/流
        enc_out = self.directed_fusion(enc_out)
        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]
