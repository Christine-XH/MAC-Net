"""
CACNetBiGate: 双向条件门控消融对照
- 主干、趋势-季节分解、季节投影与 CACNetCondGate 一致；
- 正向 CondFusion：风(u10,v10) -> 浪/流；
- 反向 BiReverseFusion：浪/流 -> 风，作为对照验证单向假设；
  反向门控初始化为 0，训练中学习是否需要浪/流反馈风场。
通道：Tp=0, Wd_sin=1, Wd_cos=2, uo=3, vo=4, u10=5, v10=6, Hs=7
"""
import torch
import torch.nn as nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
from model.CACNetCondGate import series_decomp, CondFusion


class BiReverseFusion(nn.Module):
    """浪/流 -> 风 反向条件门控调制"""
    def __init__(self, d_model, n_source=6, n_wind=2):
        super().__init__()
        self.source_idx = [0, 1, 2, 3, 4, 7]
        self.wind_idx = [5, 6]
        self.cond_gamma = nn.Linear(n_source * d_model, n_wind * d_model)
        self.cond_beta = nn.Linear(n_source * d_model, n_wind * d_model)
        self.gate_mlp = nn.Linear(n_source * d_model, n_wind)

    def forward(self, x):
        B, N, D = x.shape
        src = x[:, self.source_idx, :].reshape(B, -1)      # (B, 6D)
        gamma = self.cond_gamma(src).reshape(B, 2, D)
        beta = self.cond_beta(src).reshape(B, 2, D)
        gate = torch.sigmoid(self.gate_mlp(src)).unsqueeze(-1)  # (B, 2, 1)
        wind = x[:, self.wind_idx, :]
        modulated = wind * (1 + gate * gamma) + gate * beta
        out = x.clone()
        out[:, self.wind_idx, :] = modulated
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
        self.fusion = CondFusion(configs.d_model)        # 风 -> 浪/流
        self.reverse_fusion = BiReverseFusion(configs.d_model)  # 浪/流 -> 风
        self.seasonal_projector = nn.Linear(configs.d_model, configs.pred_len)
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        sn = seasonal / std_x
        enc_out = self.enc_embedding(sn, x_mark_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        enc_out = self.fusion(enc_out)
        enc_out = self.reverse_fusion(enc_out)
        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out[:, -self.pred_len:, :]
