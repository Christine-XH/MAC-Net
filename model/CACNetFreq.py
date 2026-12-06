import torch
import torch.nn as nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted


class FreqBranch(nn.Module):
    """FITS 式频域预测分支：rFFT -> 低通复数频率线性 -> iIRFT，显式建模周期。"""

    def __init__(self, seq_len, pred_len, cut_bins):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.full_len = seq_len + pred_len
        f_out = self.full_len // 2 + 1
        self.cut_bins = cut_bins
        # 复数线性：实部/虚部两个实数线性（频率维 cut_bins -> f_out），跨变量共享
        self.wr = nn.Linear(cut_bins, f_out)
        self.wi = nn.Linear(cut_bins, f_out)

    def forward(self, x):  # x: [B, L, N]（归一化后）
        X = torch.fft.rfft(x, dim=1)          # [B, L//2+1, N]
        X = X[:, :self.cut_bins, :]           # 低通：仅保留最低 cut_bins 个频率
        a = X.real.transpose(1, 2)            # [B, N, K]
        b = X.imag.transpose(1, 2)
        r = self.wr(a) - self.wi(b)           # 复数乘法实部
        i = self.wr(b) + self.wi(a)           # 复数乘法虚部
        Z = torch.complex(r.transpose(1, 2), i.transpose(1, 2))  # [B, f_out, N]
        y = torch.fft.irfft(Z, n=self.full_len, dim=1)           # [B, L+S, N]
        return y[:, -self.pred_len:, :]                           # [B, S, N]


class Model(nn.Module):
    """频域增强 CAC-Net：时域倒置注意力 + 频域周期分支，门控融合。"""

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_norm = configs.use_norm
        self.N = configs.enc_in

        # ---- 时域分支（原 iTransformer 倒置结构）----
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout)
        self.encoder = Encoder(
            [EncoderLayer(
                AttentionLayer(
                    FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                  output_attention=False), configs.d_model, configs.n_heads),
                configs.d_model, configs.d_ff, dropout=configs.dropout,
                activation=configs.activation) for _ in range(configs.e_layers)],
            norm_layer=nn.LayerNorm(configs.d_model))
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

        # ---- 频域分支（新技术）----
        cut_bins = getattr(configs, 'freq_cut_bins', None) or (configs.seq_len // 4 + 1)
        f_in = configs.seq_len // 2 + 1
        self.freq_branch = FreqBranch(configs.seq_len, configs.pred_len, min(cut_bins, f_in))

        # ---- 门控融合 ----
        self.gate = nn.Linear(2 * self.N, self.N)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        # 时域分支
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        y_time = self.projector(enc_out).permute(0, 2, 1)[:, :, :self.N]   # [B,S,N]

        # 频域分支
        y_freq = self.freq_branch(x_enc)                                   # [B,S,N]

        # 门控融合
        g = torch.sigmoid(self.gate(torch.cat([y_time, y_freq], dim=-1)))  # [B,S,N]
        dec_out = g * y_time + (1 - g) * y_freq

        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len:, :]
