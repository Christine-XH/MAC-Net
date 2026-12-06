"""
CACNetTimeStepEmbed: 变量级（倒置）编码独立消融对照
- 主干、趋势-季节分解、条件门控、季节投影与 CACNetCondGate 一致；
- 唯一改动：将 DataEmbedding_inverted（变量作为词元）替换为 DataEmbedding（时间步作为词元），
  编码器输出 (B, L, D) 后经线性投影还原为 (B, N, D)，以隔离“变量级编码”本身的贡献。
"""
import torch
import torch.nn as nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding
from model.CACNetCondGate import series_decomp, CondFusion


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        kernel = getattr(configs, 'moving_avg', 25)
        self.decomp = series_decomp(kernel)
        self.trend_proj = nn.Linear(configs.seq_len, configs.pred_len)
        # 时间步拼接嵌入：通道维卷积嵌入，时间步为序列维
        self.enc_embedding = DataEmbedding(configs.enc_in, configs.d_model,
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
        # 时间步维聚合后，将隐藏维投影回变量维 (B, L, D) -> (B, N, D)
        self.time_pool = nn.AdaptiveAvgPool1d(1)
        self.to_var = nn.Linear(configs.d_model, configs.enc_in * configs.d_model)
        self.fusion = CondFusion(configs.d_model)
        self.seasonal_projector = nn.Linear(configs.d_model, configs.pred_len)
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        sn = seasonal / std_x
        # 时间步嵌入：(B, L, N) -> (B, L, D)，编码器沿时间步建模
        enc_out = self.enc_embedding(sn, x_mark_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        # 时间步维平均池化 -> (B, D)，投影并 reshape 为 (B, N, D)
        pooled = self.time_pool(enc_out.permute(0, 2, 1)).squeeze(-1)  # (B, D)
        enc_out = self.to_var(pooled).view(B, N, -1)
        enc_out = self.fusion(enc_out)
        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out[:, -self.pred_len:, :]
