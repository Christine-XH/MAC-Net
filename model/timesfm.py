import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import timesfm

import copy
import math
import numpy as np
import torch
import torch.nn as nn
import timesfm
from peft import get_peft_model, LoraConfig, PeftModel
from timesfm.torch import util

revin = util.revin


class Model(nn.Module):
    """
    TimesFM 2.5 + LoRA
    - train: differentiable forward (no decode/compiled_decode)
    - infer: tfm.compile + tfm.compiled_decode
    - pred_len uses configs.pred_len only
    """

    def __init__(
        self,
        configs,
        timesfm_path,
        # LoRA
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        lora_target_modules=("qkv_proj",),
        torch_compile=False,
    ):
        super().__init__()
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)

        if self.pred_len <= 0:
            raise ValueError("configs.pred_len must be > 0")

        # 1) Load TimesFM wrapper
        self.tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            timesfm_path, torch_compile=torch_compile
        )

        # 2) Compile (used for inference only)
        self.tfm.compile(
            timesfm.ForecastConfig(
                max_context=1024,
                max_horizon=256,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=False,
                infer_is_positive=False,
                fix_quantile_crossing=True,
            )
        )
        self.fc = self.tfm.forecast_config  # cache

        # 3) Read constants from base module BEFORE LoRA
        base_module = self.tfm.model
        self.p = int(base_module.p)          # 32
        self.o = int(base_module.o)          # 128
        self.q = int(base_module.q)          # 10
        self.point_idx = 5                   # compiled_decode returns full_forecast[..., 5] as point
        self.context_limit = int(base_module.config.context_limit)

        # 4) Inject LoRA into tfm.model only (do NOT replace wrapper)
        if use_lora:
            base_copy = copy.deepcopy(base_module)
            # Key: do NOT set task_type, so PEFT will forward positional args 그대로
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                target_modules=list(lora_target_modules),
            )
            self.tfm.model = get_peft_model(base_copy, lora_cfg)
            for n, p in self.tfm.model.named_parameters():
                p.requires_grad = ("lora_" in n)
        else:
            for _, p in self.tfm.model.named_parameters():
                p.requires_grad = False

    # ---------------------- utilities ----------------------

    def print_lora_candidates(self, keyword=("qkv", "proj", "attn")):
        """If LoRA target_modules not found, run this to see Linear layer names."""
        import torch.nn as nn
        for n, m in self.tfm.model.named_modules():
            if isinstance(m, nn.Linear) and any(k in n for k in keyword):
                print(n)

    def save_lora(self, adapter_dir: str):
        """Save only LoRA adapter weights (small)."""
        if not isinstance(self.tfm.model, PeftModel):
            raise ValueError("tfm.model is not a PeftModel (LoRA not enabled).")
        self.tfm.model.save_pretrained(adapter_dir)

    def load_lora_for_infer(self, adapter_dir: str):
        """
        Load LoRA adapter onto current tfm.model, then re-compile for inference.
        """
        self.tfm.model = PeftModel.from_pretrained(self.tfm.model, adapter_dir)
        # recompile is recommended after changing model
        self.tfm.compile(self.fc)

    def merge_lora(self):
        """Merge LoRA into base weights (deployment-friendly)."""
        if isinstance(self.tfm.model, PeftModel):
            self.tfm.model = self.tfm.model.merge_and_unload()
            self.tfm.compile(self.fc)

    def _left_pad_to_patch_multiple(self, x_2d: torch.Tensor):
        """
        x_2d: (B, L)
        return x_use, m_use: (B, L_use)
        mask semantics matches TimesFM: True=padding/masked, False=valid.
        """
        B, L = x_2d.shape

        # keep latest max_context
        if L > self.fc.max_context:
            x_2d = x_2d[:, -self.fc.max_context:]
            L = self.fc.max_context

        pad = (self.p - (L % self.p)) % self.p
        if pad > 0:
            x_pad = torch.zeros((B, pad), device=x_2d.device, dtype=x_2d.dtype)
            x_use = torch.cat([x_pad, x_2d], dim=1)
            m_use = torch.cat(
                [
                    torch.ones((B, pad), device=x_2d.device, dtype=torch.bool),   # True=padding
                    torch.zeros((B, L), device=x_2d.device, dtype=torch.bool),    # False=valid
                ],
                dim=1,
            )
        else:
            x_use = x_2d
            m_use = torch.zeros_like(x_use, dtype=torch.bool)

        return x_use, m_use

    def _masked_mean_std(self, x, mask_bool):
        """
        x: (B, L) float
        mask_bool: (B, L) bool True=masked
        return mu, sigma: (B, 1)
        """
        valid = (~mask_bool).to(x.dtype)
        denom = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mu = (x * valid).sum(dim=-1, keepdim=True) / denom
        var = ((x - mu) ** 2 * valid).sum(dim=-1, keepdim=True) / denom
        sigma = torch.sqrt(var + 1e-6)
        return mu, sigma

    def _stats_and_norm_patch(self, patched_x, patched_m):
        """
        patched_x: (B, N, 32)
        patched_m: (B, N, 32) True=masked
        Returns:
          normed_x: (B, N, 32)
          mu_seq/sigma_seq: (B, N)
          last_stats: (n, mu, sigma)
        """
        B, N, _ = patched_x.shape
        n = torch.zeros(B, device=patched_x.device)
        mu = torch.zeros(B, device=patched_x.device)
        sigma = torch.zeros(B, device=patched_x.device)

        mus, sigmas = [], []
        for i in range(N):
            (n, mu, sigma), _ = util.update_running_stats(
                n, mu, sigma, patched_x[:, i], patched_m[:, i]
            )
            mus.append(mu)
            sigmas.append(sigma)

        mu_seq = torch.stack(mus, dim=1)        # (B, N)
        sigma_seq = torch.stack(sigmas, dim=1)  # (B, N)

        normed = revin(patched_x, mu_seq, sigma_seq, reverse=False)
        normed = torch.where(patched_m, 0.0, normed)
        return normed, mu_seq, sigma_seq, (n, mu, sigma)

    def _crop_history_to_fit(self, x_use, m_use, pred_len):
        """Ensure history_len + pred_len <= context_limit."""
        if x_use.shape[1] + pred_len <= self.context_limit:
            return x_use, m_use
        L_new = self.context_limit - pred_len
        L_new = (L_new // self.p) * self.p
        if L_new <= 0:
            raise ValueError(
                f"context_limit={self.context_limit} too small for pred_len={pred_len}"
            )
        return x_use[:, -L_new:], m_use[:, -L_new:]

    # ---------------------- TRAIN (differentiable) ----------------------

    def forward_train(self, x_enc, x_dec=None):
        """
        Differentiable forecasting for training.
        If x_dec is provided, uses teacher-forcing blocks for stability.
        x_enc: (B, L, 1)
        x_dec: (B, pred_len, 1) optional (ground truth future)
        returns: (B, pred_len, 1)
        """
        B, L, C = x_enc.shape
        if C != 1:
            raise ValueError("Input channel must be 1 (univariate).")
        pred_len = self.pred_len

        x_hist = x_enc.squeeze(-1)  # (B, L)
        x_use, m_use = self._left_pad_to_patch_multiple(x_hist)
        x_use, m_use = self._crop_history_to_fit(x_use, m_use, pred_len)

        # Optional global normalization (to match compiled_decode path)
        mu_g, sigma_g = None, None
        if self.fc.normalize_inputs:
            mu_g, sigma_g = self._masked_mean_std(x_use, m_use)
            x_use = revin(x_use, mu_g, sigma_g, reverse=False)

        # patchify
        N = x_use.shape[1] // self.p
        x_all = x_use.view(B, N, self.p)
        m_all = m_use.view(B, N, self.p)

        # patch running-stats normalization
        normed_all, mu_all, sigma_all, last_stats = self._stats_and_norm_patch(x_all, m_all)
        n, mu, sigma = last_stats

        steps = math.ceil(pred_len / self.o)
        preds = []

        # teacher forcing source (point forecast channel)
        y_tf = None
        if x_dec is not None:
            if x_dec.shape[1] < pred_len:
                raise ValueError(f"x_dec length {x_dec.shape[1]} < pred_len {pred_len}")
            y_tf = x_dec.squeeze(-1)  # (B, pred_len)

        for step in range(steps):
            # forward (positional args only; works with PeftModel)
            (_, _, out_ts, _), _ = self.tfm.model(normed_all, m_all, None)

            # reverse patch normalization like decode(): revin reverse with mu_all/sigma_all
            renorm = revin(out_ts, mu_all, sigma_all, reverse=True)  # shape aligns with out_ts
            renorm = renorm.view(B, -1, self.o, self.q)              # (B, tokens, 128, 10)

            pred_block = renorm[:, -1, :, :]     # (B, 128, q)
            preds.append(pred_block)

            if (step + 1) * self.o >= pred_len:
                break

            # next input block (128) for AR:
            if y_tf is not None:
                # teacher forcing: use ground-truth block
                start = step * self.o
                next_vals = y_tf[:, start:start + self.o]  # (B, 128)
            else:
                # pure AR: feed previous prediction (point channel)
                next_vals = pred_block[:, :, self.point_idx]  # (B, 128)

            next_in = next_vals.view(B, self.o // self.p, self.p)          # (B, 4, 32)
            next_m = torch.zeros_like(next_in, dtype=torch.bool)           # all valid

            # update running stats on raw (already globally-normalized) values
            new_mus, new_sigmas = [], []
            for i in range(next_in.size(1)):  # 4
                (n, mu, sigma), _ = util.update_running_stats(n, mu, sigma, next_in[:, i], next_m[:, i])
                new_mus.append(mu)
                new_sigmas.append(sigma)
            mu_new = torch.stack(new_mus, dim=1)        # (B, 4)
            sigma_new = torch.stack(new_sigmas, dim=1)  # (B, 4)

            # append raw + stats
            x_all = torch.cat([x_all, next_in], dim=1)
            m_all = torch.cat([m_all, next_m], dim=1)
            mu_all = torch.cat([mu_all, mu_new], dim=1)
            sigma_all = torch.cat([sigma_all, sigma_new], dim=1)

            # re-normalize
            normed_all = revin(x_all, mu_all, sigma_all, reverse=False)
            normed_all = torch.where(m_all, 0.0, normed_all)

            # keep within context_limit
            if x_all.size(1) * self.p > self.context_limit:
                keep = self.context_limit // self.p
                x_all = x_all[:, -keep:]
                m_all = m_all[:, -keep:]
                mu_all = mu_all[:, -keep:]
                sigma_all = sigma_all[:, -keep:]
                normed_all = normed_all[:, -keep:]

        # concat blocks -> (B, >=pred_len, q) then slice
        full = torch.cat(preds, dim=1)[:, :pred_len, :]  # (B, pred_len, q)

        # reverse global normalization if enabled
        if self.fc.normalize_inputs:
            # mu_g/sigma_g: (B,1) -> broadcast to (B,pred_len,1)
            full = revin(full, mu_g.unsqueeze(-1), sigma_g.unsqueeze(-1), reverse=True)

        point = full[:, :, self.point_idx]  # (B, pred_len)
        return point.unsqueeze(-1)

    # ---------------------- INFER (compiled_decode) ----------------------

    @torch.no_grad()
    def forward_infer(self, x_enc):
        """
        Fast inference using compiled_decode. Not differentiable.
        x_enc: (B, L, 1) -> (B, pred_len, 1)
        """
        B, L, C = x_enc.shape
        if C != 1:
            raise ValueError("Input channel must be 1 (univariate).")
        pred_len = self.pred_len

        x_hist = x_enc.squeeze(-1)
        x_use, m_use = self._left_pad_to_patch_multiple(x_hist)
        x_use, m_use = self._crop_history_to_fit(x_use, m_use, pred_len)

        inputs_np = x_use.detach().cpu().numpy().astype(np.float32)
        masks_np = m_use.detach().cpu().numpy().astype(np.bool_)

        point_forecast, _ = self.tfm.compiled_decode(pred_len, inputs_np, masks_np)
        out = torch.from_numpy(point_forecast).to(x_enc.device).unsqueeze(-1)
        return out

    # ---------------------- unified forward ----------------------

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        """
        Default behavior:
        - model.train(): uses forward_train (differentiable)
        - model.eval():  uses forward_infer (compiled_decode)
        """
        if self.training:
            return self.forward_train(x_enc, x_dec=x_dec)
        else:
            return self.forward_infer(x_enc)


# class Model(nn.Module):
#     """
#     Decomposition-Linear
#     """
#     def __init__(self, configs):
#         super(Model, self).__init__()
#         self.seq_len = configs.seq_len
#         self.pred_len = configs.pred_len

#         # Decompsition Kernel Size
#         timesfm_path = "/remote-home/share/dmb_nas2/chenyuwei/timesfm-2.5-200m-pytorch"
#         self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(timesfm_path)
        
#         self.model.compile(
#             timesfm.ForecastConfig(
#                 max_context=1024,
#                 max_horizon=1024,
#                 normalize_inputs=True,
#                 use_continuous_quantile_head=True,
#                 force_flip_invariance=True,
#                 infer_is_positive=True,
#                 fix_quantile_crossing=True,
#             )
#         )
        
#         for name, p in torch_model.named_parameters():
#             p.requires_grad = False
#     def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
#         # x: [Batch, Input length, Channel]
        
#         B, L, C = x_enc.shape
#         if C == 1:
#             x_enc = x_enc.squeeze(dim=-1)
#             x_enc = np.array(x_enc).tolist()
#             point_forecast, quantile_forecast = self.model.forecast(
#                 horizon=self.pred_len,
#                 inputs=x_enc
#             )
#             out = torch.from_numpy(point_forecast).unsqueeze(dim=-1)
#         else:
#             # error
#             print("Input channel must be 1")
#             raise 
#         return out # to [Batch, Output length, Channel]
