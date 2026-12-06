import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted


class InceptionBlock(nn.Module):
    """多尺度 2D 卷积（沿周期内相位维），残差。"""

    def __init__(self, channels):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(channels, channels, kernel_size=(1, k), padding="same")
            for k in (1, 3, 5)])

    def forward(self, x):
        out = sum(F.gelu(c(x)) for c in self.convs)
        return x + out


class PeriodEnhancer(nn.Module):
    """TimesNet 式多周期增强：rFFT 选主周期 -> 2D reshape -> Inception -> 折叠，加权 + 残差。"""

    def __init__(self, num_vars, top_k=3):
        super().__init__()
        self.k = top_k
        self.blocks = nn.ModuleList([InceptionBlock(num_vars) for _ in range(top_k)])

    def forward(self, x):  # x: [B, L, N]
        B, L, N = x.shape
        xf = torch.fft.rfft(x, dim=1)
        freq = xf.abs().mean(dim=(0, 2))      # [L//2+1]
        freq[0] = 0                           # 去掉直流
        top_w, top_i = freq.topk(self.k)
        weights = F.softmax(top_w, dim=0)
        res = torch.zeros_like(x)
        for j in range(self.k):
            f = top_i[j].item()
            period = f if f > 0 else 1
            pad = (period - L % period) % period
            if pad > 0:
                xp = torch.cat([x, torch.zeros(B, pad, N, device=x.device)], dim=1)
            else:
                xp = x
            length = xp.shape[1]
            # [B, length//p, p, N] -> [B, N, length//p, p]
            z = xp.reshape(B, length // period, period, N).permute(0, 3, 1, 2)
            z = self.blocks[j](z)
            # -> [B, H*W, N]
            z = z.permute(0, 2, 3, 1).reshape(B, -1, N)[:, :L, :]
            res = res + weights[j] * z
        return x + res


class Model(nn.Module):
    """周期增强 CAC-Net：TimesNet 式多周期 2D 卷积 + 倒置变量注意力。"""

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_norm = configs.use_norm
        self.N = configs.enc_in

        # 时间维多周期增强（新技术，做进主干）
        self.enhancer = PeriodEnhancer(self.N, top_k=getattr(configs, 'period_topk', 3))

        # 倒置 CAC-Net（跨变量）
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

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        x_enc = self.enhancer(x_enc)                       # 时间维多周期增强

        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :self.N]

        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len:, :]
