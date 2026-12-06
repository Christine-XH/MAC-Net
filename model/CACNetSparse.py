"""
CACNetSparse: 零参数有向注意力掩码
- 风Q只看风；浪Q看风+浪不看流；流Q看所有
- 时间特征token全部允许（它们是协变量）
- 不增加任何参数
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


class DirectedMask:
    """有向掩码: True=屏蔽。变量顺序 风[5,6] 浪[0,1,2,7] 流[3,4]"""
    def __init__(self, n_var, n_mark, B, device):
        wind, wave, cur = [5, 6], [0, 1, 2, 7], [3, 4]
        L = n_var + n_mark
        m = torch.zeros(L, L, dtype=torch.bool)
        for q in wind:                       # 风Q 不看浪/流
            for k in wave + cur:
                m[q, k] = True
        for q in wave:                       # 浪Q 不看流
            for k in cur:
                m[q, k] = True
        # 流Q 全允许；时间token相关全允许
        self._mask = m.unsqueeze(0).unsqueeze(0).expand(B, 1, L, L).to(device)
    @property
    def mask(self):
        return self._mask


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_var = configs.enc_in
        kernel = getattr(configs, 'moving_avg', 25)
        self.decomp = series_decomp(kernel)
        self.trend_proj = nn.Linear(configs.seq_len, configs.pred_len)
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model,
                                                    configs.embed, configs.freq, configs.dropout)
        # mask_flag=True 才能用自定义mask
        self.layers = nn.ModuleList([
            EncoderLayer(
                AttentionLayer(
                    FullAttention(True, configs.factor, attention_dropout=configs.dropout,
                                  output_attention=False), configs.d_model, configs.n_heads),
                configs.d_model, configs.d_ff,
                dropout=configs.dropout, activation=configs.activation
            ) for _ in range(configs.e_layers)
        ])
        self.norm = nn.LayerNorm(configs.d_model)
        self.seasonal_projector = nn.Linear(configs.d_model, configs.pred_len)
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        sn = seasonal / std_x
        enc_out = self.enc_embedding(sn, x_mark_enc)
        n_mark = enc_out.shape[1] - self.n_var
        amask = DirectedMask(self.n_var, n_mark, B, enc_out.device)
        for layer in self.layers:
            enc_out, _ = layer(enc_out, attn_mask=amask)
        enc_out = self.norm(enc_out)
        s_norm = self.seasonal_projector(enc_out).permute(0, 2, 1)[:, :, :N]
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out[:, -self.pred_len:, :]
