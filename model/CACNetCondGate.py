"""
CACNetCondGate: 条件动态门控（样本相关）
- v1 FiLM的gate是固定标量，所有样本相同
- 这里gate根据当前风场状态动态计算：大风时风→浪流注入强，小风时不注入
- gate = sigmoid(MLP(风场token表示))，对每个目标变量独立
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


class CondFusion(nn.Module):
    """风→浪/流 条件动态门控调制"""
    def __init__(self, d_model, n_wind=2, n_target=6):
        super().__init__()
        self.wind_idx = [5, 6]
        self.target_idx = [0, 1, 2, 3, 4, 7]
        # 风状态 → 每个目标变量的 gamma/beta
        self.cond_gamma = nn.Linear(n_wind * d_model, n_target * d_model)
        self.cond_beta = nn.Linear(n_wind * d_model, n_target * d_model)
        # 动态门控：风状态 → 每个目标变量一个gate
        self.gate_mlp = nn.Linear(n_wind * d_model, n_target)

    def forward(self, x):
        B, N, D = x.shape
        wind = x[:, self.wind_idx, :].reshape(B, -1)        # (B, 2D)
        gamma = self.cond_gamma(wind).reshape(B, 6, D)       # (B, 6, D)
        beta = self.cond_beta(wind).reshape(B, 6, D)
        gate = torch.sigmoid(self.gate_mlp(wind)).unsqueeze(-1)  # (B, 6, 1)
        tgt = x[:, self.target_idx, :]
        modulated = tgt * (1 + gate * gamma) + gate * beta
        out = x.clone()
        out[:, self.target_idx, :] = modulated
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
        self.fusion = CondFusion(configs.d_model)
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
        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out[:, -self.pred_len:, :]
