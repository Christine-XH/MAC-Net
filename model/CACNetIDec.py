import torch
import torch.nn as nn
from layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer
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
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class Model(nn.Module):
    """
    CAC-Net-IDec: inverted embedding + encoder-decoder + cross attention
    保留inverted embedding（变量当token），但用完整encoder-decoder结构
    """
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in

        kernel = getattr(configs, 'moving_avg', 25)
        self.decomp = series_decomp(kernel)
        self.trend_proj = nn.Linear(configs.seq_len, configs.pred_len)

        # inverted embedding（保留）
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model,
                                                      configs.embed, configs.freq, configs.dropout)
        # encoder
        self.encoder = Encoder(
            [EncoderLayer(
                AttentionLayer(
                    FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=False),
                    configs.d_model, configs.n_heads),
                configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation
            ) for _ in range(configs.e_layers)],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

        # decoder: 对pred_len个未来时间步做embedding，cross attend到encoder输出
        self.dec_embedding = nn.Embedding(configs.pred_len, configs.d_model)
        self.decoder = Decoder(
            [DecoderLayer(
                AttentionLayer(
                    FullAttention(True, configs.factor, attention_dropout=configs.dropout, output_attention=False),
                    configs.d_model, configs.n_heads),
                AttentionLayer(
                    FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=False),
                    configs.d_model, configs.n_heads),
                configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation,
            ) for _ in range(configs.d_layers)],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
            projection=nn.Linear(configs.d_model, configs.enc_in, bias=True)
        )
        self.seasonal_gate = nn.Parameter(torch.zeros(configs.enc_in))

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        B, L, N = x_enc.shape
        std_x = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        seasonal, trend = self.decomp(x_enc)
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)

        # encoder: 变量token
        sn = seasonal / std_x
        enc_out = self.enc_embedding(sn, x_mark_enc)  # B, N, d_model
        enc_out, _ = self.encoder(enc_out, attn_mask=None)

        # decoder: pred_len个时间步token，cross attend到encoder输出
        dec_idx = torch.arange(self.pred_len, device=x_enc.device)
        dec_in = self.dec_embedding(dec_idx).unsqueeze(0).expand(B, -1, -1)  # B, pred_len, d_model
        s_out = self.decoder(dec_in, enc_out, x_mask=None, cross_mask=None)  # B, pred_len, N

        alpha = torch.sigmoid(self.seasonal_gate).view(1, 1, N)
        dec_out = alpha * trend_out + (1 - alpha) * s_out
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]
