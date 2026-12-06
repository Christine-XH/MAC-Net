import torch
import torch.nn as nn
import torch.nn.functional as F


def fft_for_period(x, k=3):
    """沿时间维做 FFT，取能量最高的 k 个主周期。返回周期长度列表。"""
    B, L, N = x.shape
    xf = torch.fft.rfft(x, dim=1)
    freq_energy = torch.mean(torch.abs(xf) ** 2, dim=(0, 2))
    freq_energy[0] = 0.0
    topk = torch.topk(freq_energy, k=min(k, freq_energy.numel())).indices
    periods = []
    for f in topk.tolist():
        if f == 0:
            continue
        periods.append(max(2, int(round(L / f))))
    return periods


class TimesBlock(nn.Module):
    def __init__(self, seq_len, pred_len, d_model, d_ff, top_k, dropout):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.top_k = top_k
        self.conv = nn.Sequential(
            nn.Conv2d(d_model, d_ff, kernel_size=(1, 1), bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(d_ff, d_model, kernel_size=(1, 1), bias=False),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: B L N D
        B, L, N, D = x.shape
        periods = fft_for_period(x.reshape(B, L, -1), k=self.top_k)
        if not periods:
            periods = [max(2, L // 4)]

        outs = []
        for p in periods:
            n_col = (L + p - 1) // p
            pad_len = n_col * p - L
            # 时间维补齐：B L N D -> B N L D，沿 L 维 replicate 补齐后还原
            xt = x.permute(0, 2, 1, 3)
            xt = F.pad(xt, (0, 0, 0, pad_len), mode="replicate")
            xp = xt.permute(0, 2, 1, 3)  # B (n_col*p) N D
            # B (p n_col) N D -> B p n_col N D
            xp = xp.reshape(B, p, n_col, N, D)
            # 卷积作用在 (p, n_col) 二维网格上：B D p (n_col*N)
            xp = xp.permute(0, 4, 1, 2, 3).reshape(B, D, p, n_col * N)
            xp = self.conv(xp)
            xp = xp.reshape(B, D, p, n_col, N).permute(0, 2, 3, 4, 1)
            xp = xp.reshape(B, n_col * p, N, D)[:, :L]
            outs.append(xp)
        out = torch.stack(outs, dim=0).mean(dim=0)
        return self.norm(x + out)


class TimesNet(nn.Module):
    """
    TimesNet: Temporal 2D-Variation Modeling
    Paper link: https://arxiv.org/abs/2210.02186
    签名与仓库基线一致: forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.use_norm = getattr(configs, "use_norm", True)
        self.top_k = getattr(configs, "factor", 3)

        self.embed = nn.Linear(1, configs.d_model)
        self.blocks = nn.ModuleList([
            TimesBlock(configs.seq_len, configs.pred_len, configs.d_model,
                       configs.d_ff, self.top_k, configs.dropout)
            for _ in range(configs.e_layers)
        ])
        self.head = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, L, N = x_enc.shape

        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev

        # B L N -> B L N 1 -> B L N D
        x = self.embed(x_enc.unsqueeze(-1))
        for blk in self.blocks:
            x = blk(x)
        # 沿 d_model 维压缩回通道：B L N D -> B L N
        x = x.mean(dim=-1)
        # B L N -> B N L -> pred
        x = x.permute(0, 2, 1)
        dec_out = self.head(x).permute(0, 2, 1)

        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return dec_out[:, -self.pred_len:, :]


Model = TimesNet
