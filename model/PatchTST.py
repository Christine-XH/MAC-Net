import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer


class PatchTST(nn.Module):
    """
    PatchTST: A Time Series is Worth 64 Words (通道独立 + patch 编码)
    Paper link: https://arxiv.org/abs/2211.14730
    输入/输出签名与仓库其它基线一致: forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.use_norm = getattr(configs, "use_norm", True)

        self.patch_len = min(getattr(configs, "patch_len", 16), self.seq_len)
        self.stride = min(getattr(configs, "stride", 8), self.patch_len)
        self.patch_num = int(np.ceil((self.seq_len - self.patch_len) / self.stride)) + 1

        # patch 投影：每个通道独立处理
        self.patch_proj = nn.Linear(self.patch_len, configs.d_model)
        self.pos_proj = nn.Parameter(torch.randn(1, self.patch_num, configs.d_model) * 0.02)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor,
                                      attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads),
                    configs.d_model, configs.d_ff,
                    dropout=configs.dropout, activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model)
        )
        # 展平 patch 后线性预测
        self.head = nn.Linear(configs.d_model * self.patch_num, self.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape

        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev

        # B L N -> B N L (通道独立)
        x = x_enc.permute(0, 2, 1)
        # 尾部补齐，使 unfold 能取满 patch_num 个 patch
        target_len = (self.patch_num - 1) * self.stride + self.patch_len
        if target_len > L:
            x = F.pad(x, (0, target_len - L), mode="replicate")
        # patch: B N L -> B N patch_num patch_len
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # B N patch_num d_model
        x = self.patch_proj(x)
        x = x + self.pos_proj.unsqueeze(1)

        # 合并通道到 batch 维做编码
        x = x.reshape(B * N, self.patch_num, -1)
        x, _ = self.encoder(x, attn_mask=None)
        x = x.reshape(B, N, self.patch_num, -1)
        x = x.reshape(B, N, -1)

        # B N pred_len -> B pred_len N
        dec_out = self.head(x).permute(0, 2, 1)

        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return dec_out[:, -self.pred_len:, :]


Model = PatchTST
