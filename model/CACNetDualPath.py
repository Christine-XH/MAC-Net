"""
CACNetDualPath: 双路径并行
- 全局路径：全变量inverted self-attention（保持CAC-Net原貌）
- 局域路径：风[5,6]、浪[0,1,2,7]、流[3,4]各自独立小encoder
- 逐变量门控融合两条路径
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


def make_encoder(d_model, n_heads, d_ff, n_layers, dropout, activation):
    return Encoder(
        [
            EncoderLayer(
                AttentionLayer(
                    FullAttention(False, factor=3, attention_dropout=dropout,
                                  output_attention=False), d_model, n_heads),
                d_model, d_ff, dropout=dropout, activation=activation
            ) for _ in range(n_layers)
        ],
        norm_layer=nn.LayerNorm(d_model)
    )


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_var = configs.enc_in
        d = configs.d_model
        dl = d // 2   # 局域路径用小维度
        kernel = getattr(configs, 'moving_avg', 25)
        self.decomp = series_decomp(kernel)
        self.trend_proj = nn.Linear(configs.seq_len, configs.pred_len)

        self.embedding = DataEmbedding_inverted(configs.seq_len, d,
                                                configs.embed, configs.freq, configs.dropout)
        # 全局路径
        self.global_enc = make_encoder(d, configs.n_heads, configs.d_ff,
                                       configs.e_layers, configs.dropout, configs.activation)
        # 局域路径：三组独立小encoder
        self.wave_idx = [0, 1, 2, 7]; self.cur_idx = [3, 4]; self.wind_idx = [5, 6]
        self.wave_emb = nn.Linear(configs.seq_len, dl)
        self.cur_emb = nn.Linear(configs.seq_len, dl)
        self.wind_emb = nn.Linear(configs.seq_len, dl)
        self.wave_enc = make_encoder(dl, 4, dl * 2, 1, configs.dropout, configs.activation)
        self.cur_enc = make_encoder(dl, 4, dl * 2, 1, configs.dropout, configs.activation)
        self.wind_enc = make_encoder(dl, 4, dl * 2, 1, configs.dropout, configs.activation)
        # 局域输出映射回pred_len
        self.local_proj = nn.ModuleDict({
            'wave': nn.Linear(dl, configs.pred_len),
            'cur': nn.Linear(dl, configs.pred_len),
            'wind': nn.Linear(dl, configs.pred_len),
        })

        self.global_projector = nn.Linear(d, configs.pred_len)
        # 双路径融合门控（逐变量）
        self.path_gate = nn.Parameter(torch.zeros(configs.enc_in))
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)
        sn = seasonal / std_x  # (B,L,N)

        # 全局路径
        g = self.embedding(sn, x_mark_enc)
        g, _ = self.global_enc(g, attn_mask=None)
        g = g[:, :N, :]
        g = self.global_projector(g).permute(0, 2, 1)  # (B,pred,N)

        # 局域路径：分组
        sv = sn.permute(0, 2, 1)  # (B,N,L)
        def local(indices, emb, enc, proj):
            h = sv[:, indices, :]          # (B,k,L)
            h = emb(h)                     # (B,k,dl)
            h, _ = enc(h, attn_mask=None)
            return proj(h).permute(0, 2, 1)  # (B,pred,k)
        lw = local(self.wave_idx, self.wave_emb, self.wave_enc, self.local_proj['wave'])
        lc = local(self.cur_idx, self.cur_emb, self.cur_enc, self.local_proj['cur'])
        li = local(self.wind_idx, self.wind_emb, self.wind_enc, self.local_proj['wind'])
        loc = torch.zeros_like(g)
        loc[:, :, self.wave_idx] = lw
        loc[:, :, self.cur_idx] = lc
        loc[:, :, self.wind_idx] = li

        # 路径融合
        pg = torch.sigmoid(self.path_gate).view(1, 1, N)
        s_norm = pg * g + (1 - pg) * loc
        s_out = s_norm * std_x
        alpha = torch.sigmoid(self.seasonal_gate).pow(2).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out[:, -self.pred_len:, :]
