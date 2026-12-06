import math
import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
import numpy as np
from sympy import isprime
from typing import List, Optional
from dataclasses import dataclass, field
from torch import Tensor

# ==========================================
# 1. 基础辅助组件 (Helpers & Utils)
# ==========================================
def find_next_prime(start, seen_primes):
    candidate = start + 1
    while True:
        if isprime(candidate) and candidate not in seen_primes:
            return candidate
        candidate += 1

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.gamma

# ==========================================
# [新增] DTW 局部时间规整对齐层
# ==========================================
class DTWAlignmentLayer(nn.Module):
    """
    基于 Soft-DTW 思想的可微时间规整对齐层 (Differentiable Temporal Alignment)
    利用带局部约束 (Sakoe-Chiba Band) 的软对齐矩阵，实现与 DTW 相同的相位对齐效果，
    同时保持完全可微且支持 GPU 并行加速，不改变原始特征的绝对量级。
    """
    def __init__(self, window_size=3, temperature=0.1):
        super().__init__()
        # window_size: 允许的最大时间偏移步长 (DTW 约束窗口)
        self.window_size = window_size
        self.temperature = temperature

    def forward(self, query, key):
        # query: 当前序列 x [B, L, D]
        # key: 检索出的记忆 memory_repr_raw [B, L, D]
        B, L, D = query.shape
        
        # 1. 计算成对距离矩阵 (Euclidean distance) -> [B, L, L]
        # dist[b, i, j] 表示 x 的第 i 个时间点与 memory 的第 j 个时间点的特征距离
        dist = torch.cdist(query, key, p=2.0)
        
        # 2. 构建 Sakoe-Chiba Band (局部窗口约束)
        # 防止过度规整导致波形彻底扭曲，只允许在 window_size 范围内对齐
        idx = torch.arange(L, device=query.device)
        mask = torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1)) > self.window_size # [L, L]
        
        # 将带外区域的距离设为无穷大，禁止对齐
        dist = dist.masked_fill(mask.unsqueeze(0), float('inf'))
        
        # 3. 软对齐矩阵 (Soft Alignment)
        # 距离越小，对齐权重越高
        sim = -dist / self.temperature
        attn = F.softmax(sim, dim=-1) # [B, L, L]
        
        # 4. 执行规整
        # 根据 DTW 对齐路径，对 memory_repr 进行重组
        aligned_memory = torch.bmm(attn, key) # [B, L, D]
        
        return aligned_memory

# ==========================================
# 2. Engram 核心模块 (保持原样不动)
# ==========================================
class PatchHasher(nn.Module):
    def __init__(self, d_model, n_bits=16):
        super().__init__()
        self.n_bits = n_bits
        self.proj = nn.Parameter(torch.randn(d_model, n_bits), requires_grad=False)
        self.powers = nn.Parameter(2**torch.arange(n_bits), requires_grad=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.norm(x) 
        projected = x @ self.proj 
        binary_code = projected > 0
        patch_ids = (binary_code.int() * self.powers).sum(dim=-1)
        return patch_ids.long()

class NgramHashMapping(nn.Module):
    def __init__(self, configs, layer_id: int):
        super().__init__()
        self.max_ngram_size = configs.max_ngram_size
        self.n_head_per_ngram = configs.n_head_per_ngram
        self.pad_id = configs.pad_id
        
        tokenizer_vocab_size = 2 ** configs.lsh_n_bits
        max_long = np.iinfo(np.int64).max
        half_bound = max(1, int(max_long // tokenizer_vocab_size) // 2)
        
        g = np.random.default_rng(int(configs.seed + 10007 * layer_id))
        multipliers_np = g.integers(low=0, high=half_bound, size=(self.max_ngram_size,), dtype=np.int64) * 2 + 1 

        seen_primes = set()
        vocab_sizes_np = np.zeros((self.max_ngram_size - 1, self.n_head_per_ngram), dtype=np.int64)
        for ngram in range(2, self.max_ngram_size + 1):
            current_prime = configs.engram_vocab_size[ngram - 2] - 1
            for head_idx in range(self.n_head_per_ngram):
                found_prime = find_next_prime(current_prime, seen_primes)
                seen_primes.add(found_prime)
                vocab_sizes_np[ngram - 2, head_idx] = found_prime
                current_prime = found_prime

        self.register_buffer("multipliers", torch.tensor(multipliers_np, dtype=torch.long))
        self.register_buffer("head_vocab_sizes", torch.tensor(vocab_sizes_np, dtype=torch.long))
        self.vocab_sizes_list = vocab_sizes_np.tolist()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        base_shifts = [input_ids]
        for k in range(1, self.max_ngram_size):
            shifted = F.pad(input_ids, (k, 0), mode='constant', value=self.pad_id)[:, :-k]
            base_shifts.append(shifted)
            
        all_hashes = []
        for n in range(2, self.max_ngram_size + 1):
            mix = base_shifts[0] * self.multipliers[0]
            for k in range(1, n):
                mix = torch.bitwise_xor(mix, base_shifts[k] * self.multipliers[k])
            for j in range(self.n_head_per_ngram):
                all_hashes.append(mix % self.head_vocab_sizes[n - 2, j])
                
        return torch.stack(all_hashes, dim=2)

class MultiHeadEmbedding(nn.Module):
    def __init__(self, list_of_N: List[int], D: int):
        super().__init__()
        offsets = [0]
        for n in list_of_N[:-1]:
            offsets.append(offsets[-1] + n)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        self.embedding = nn.Embedding(num_embeddings=sum(list_of_N), embedding_dim=D)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        shifted_input_ids = input_ids + self.offsets
        return self.embedding(shifted_input_ids)

class ShortConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size=4, dilation=1, hc_mult=4):
        super().__init__()
        total_channels = hidden_size * hc_mult
        self.conv = nn.Conv1d(
            in_channels=total_channels, out_channels=total_channels,
            kernel_size=kernel_size, groups=total_channels, bias=False,
            padding=(kernel_size - 1) * dilation, dilation=dilation,
        )
        self.norms = nn.ModuleList([RMSNorm(hidden_size) for _ in range(hc_mult)])
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, G, C = x.shape
        x_norm = torch.cat([self.norms[i](x[:, :, i, :]) for i in range(G)], dim=-1)
        x_bct = x_norm.transpose(1, 2)            
        y_bct = self.conv(x_bct)[..., :T]         
        y_bct = self.act_fn(y_bct)
        return y_bct.transpose(1, 2).view(B, T, G, C).contiguous()

class Engram(nn.Module):
    def __init__(self, layer_id, configs):
        super().__init__()
        self.configs = configs
        self.engram_inner_dim = configs.d_model // configs.hc_mult 

        self.hash_mapping = NgramHashMapping(configs, layer_id)
        list_of_vocab_sizes = [size for sizes in self.hash_mapping.vocab_sizes_list for size in sizes]
        self.multi_head_embedding = MultiHeadEmbedding(
            list_of_N=list_of_vocab_sizes,
            D=configs.n_embed_per_ngram // configs.n_head_per_ngram,
        )
        
        self.short_conv = ShortConv(
            hidden_size=self.engram_inner_dim, kernel_size=configs.shortcov_kernel_size,
            dilation=configs.max_ngram_size, hc_mult=configs.hc_mult,
        )
        
        engram_hidden_size = (configs.max_ngram_size - 1) * configs.n_embed_per_ngram
        self.value_proj = nn.Linear(engram_hidden_size, self.engram_inner_dim)
        self.key_projs = nn.ModuleList([nn.Linear(engram_hidden_size, self.engram_inner_dim) for _ in range(configs.hc_mult)])
        self.norm1 = nn.ModuleList([RMSNorm(self.engram_inner_dim) for _ in range(configs.hc_mult)])
        self.norm2 = nn.ModuleList([RMSNorm(self.engram_inner_dim) for _ in range(configs.hc_mult)])

    def forward(self, hidden_states, input_ids):
        hash_input_ids = self.hash_mapping(input_ids) 
        embeddings = self.multi_head_embedding(hash_input_ids).flatten(start_dim=-2) 
        
        gates = []
        for hc_idx in range(self.configs.hc_mult):
            key = self.key_projs[hc_idx](embeddings)      
            normed_key = self.norm1[hc_idx](key)

            query = hidden_states[:, :, hc_idx, :]        
            normed_query = self.norm2[hc_idx](query)
            
            gate = (normed_key * normed_query).sum(dim=-1) / math.sqrt(self.engram_inner_dim) 
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gate = gate.sigmoid().unsqueeze(-1)           
            gates.append(gate)
            
        gates = torch.stack(gates, dim=2)                 
        value = gates * self.value_proj(embeddings).unsqueeze(2) 
        output = value # + self.short_conv(value)           
        return output 

# ==========================================
# 3. 蒸馏器外壳与核心组件
# ==========================================
class EngramLayerWrapper(nn.Module):
    def __init__(self, layer_id, configs):
        super().__init__()
        self.hc_mult = configs.hc_mult
        self.engram = Engram(layer_id=layer_id, configs=configs) 

    def forward(self, x, patch_ids):
        B, L, D = x.shape
        x_hc = x.view(B, L, self.hc_mult, D // self.hc_mult)
        memory_out = self.engram(x_hc, patch_ids)
        return memory_out.view(B, L, D)
    

class PatternDistiller_TSMem(nn.Module):
    """
    重构版 TS-Memory 蒸馏器 (仅引入 DTW 规整)
    保持原始动态尺度归一化博弈与所有的量级逻辑不变。
    """
    def __init__(self, layer_id, configs, d_model):
        super().__init__()
        self.configs = configs
        self.lambda_anchor = getattr(configs, 'lambda_anchor', 0.1)
        
        # 基础组件
        self.hasher = PatchHasher(d_model, n_bits=configs.lsh_n_bits)
        self.engram_wrapper = EngramLayerWrapper(layer_id=layer_id, configs=configs)
        
        # ==========================================
        # [新增] DTW 对齐层
        # ==========================================
        # window_size=3 表示允许历史记忆前后偏移最多3个时间步来匹配当前波形
        dtw_window = getattr(configs, 'dtw_window', 3)
        self.dtw_aligner = DTWAlignmentLayer(window_size=dtw_window, temperature=0.1)

        # ==========================================
        # 可学习的路由网络 (Learnable Router)
        # ==========================================
        self.router = nn.Sequential(
            nn.Linear(d_model + 1, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2) 
        )
        self.temperature = getattr(configs, 'gumbel_tau', 1.0) 

        # 将偏置归零，让绝对公平的数学博弈来主导一切
        nn.init.constant_(self.router[-1].bias[0], 0.0)  
        nn.init.constant_(self.router[-1].bias[1], 0.0)   

        # ==========================================
        # 基于几何相似度的后验置信度评估器
        # ==========================================
        self.conf_temperature = nn.Parameter(torch.tensor(5.0))
        self.conf_bias = nn.Parameter(torch.tensor(0.0))

        # ==========================================
        # 演化特征投射层 (Feature Projector)
        # ==========================================
        self.evo_projector = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )

    def forward(self, x, patch_entropies=None, is_test=False):
        B_nvar, patch_nums, dim = x.shape
        
        # --- 步骤 1: 数据驱动的动态路由 ---
        if patch_entropies is not None:
            router_input = torch.cat([x, patch_entropies.unsqueeze(-1)], dim=-1)
        else:
            router_input = torch.cat([x, torch.zeros((B_nvar, patch_nums, 1), device=x.device)], dim=-1)
            
        router_logits = self.router(router_input) 
        
        if self.training:
            # 训练阶段：Gumbel-Softmax 二值采样 (保留梯度)
            route_decision = F.gumbel_softmax(router_logits, tau=self.temperature, hard=True, dim=-1)
            keep_mask = route_decision[..., 1] 
        else:
            # 推理阶段：Argmax 取确信度高的
            keep_mask = (router_logits[..., 1] > router_logits[..., 0]).float()
            
        # --- 步骤 2: 局部对齐与哈希检索 ---
        x_mean = x.mean(dim=-1, keepdim=True)
        x_std = x.std(dim=-1, keepdim=True) + 1e-5
        x_norm = (x - x_mean) / x_std

        patch_ids = self.hasher(x_norm)
        
        # 获取最原始的记忆
        memory_repr_raw = self.engram_wrapper(x, patch_ids) 
        
        # ==========================================================
        # --- 步骤 3: DTW 相位规整 (唯一的新增逻辑) ---
        # ==========================================================
        # 通过 Soft-DTW 让提取出来的历史记忆向当前的输入 x 在时间轴上进行局部对齐，
        # 消除时间滞后/提前带来的重构误差，且不改变原有的振幅量级。
        memory_repr = self.dtw_aligner(x, memory_repr_raw)
        
        # --- 步骤 4: 特征映射投射 ---
        pred_residual = self.evo_projector(memory_repr)

        # --- 步骤 5: 几何后验置信度评估 ---
        # 利用规整对齐后的记忆计算余弦相似度，避免因为时间错位导致的相似度误判
        cos_sim = F.cosine_similarity(x, memory_repr, dim=-1)
        conf_score = torch.sigmoid(cos_sim * self.conf_temperature + self.conf_bias)        

        # ==========================================================
        # --- 步骤 6: 动态尺度归一化博弈 (Normalized Game-Theoretic Routing) ---
        # ==========================================================
        codebook_loss = F.mse_loss(memory_repr, x.detach(), reduction='none').mean(dim=-1)
        commitment_loss = F.mse_loss(memory_repr.detach(), x, reduction='none').mean(dim=-1)
        l_recon_all = codebook_loss + 0.25 * commitment_loss  # [B_nvar, patch_nums]
        anchor_loss_all = (pred_residual ** 2).mean(dim=-1)   # [B_nvar, patch_nums]

        # 动态尺度归一化
        norm_recon = l_recon_all.detach() / (l_recon_all.detach().mean() + 1e-6)
        norm_anchor = anchor_loss_all.detach() / (anchor_loss_all.detach().mean() + 1e-6)
        
        if patch_entropies is None:
            patch_entropies = torch.ones_like(norm_recon) * 0.5
            
        penalty_open = norm_recon * (1.0 - patch_entropies.detach())
        penalty_close = norm_anchor * patch_entropies.detach()

        router_loss = (keep_mask * penalty_open + (1.0 - keep_mask) * penalty_close).mean()

        final_recon_loss = (keep_mask.detach() * l_recon_all).mean()
        final_anchor_loss = ((1.0 - keep_mask.detach()) * anchor_loss_all).mean()
        
        total_distill_loss = final_recon_loss + self.lambda_anchor * final_anchor_loss + router_loss

        # --- 步骤 7: 组装最终残差 ---
        final_gate = keep_mask * conf_score 
        final_residual = final_gate.unsqueeze(-1) * pred_residual

        distill_stats = None
        if is_test:
            distill_stats = {
                'keep_mask': keep_mask.detach().cpu(),    
                'conf_score': conf_score.detach().cpu(),  
                'memory_repr_raw': memory_repr_raw.detach().cpu(), # 规整前
                'memory_repr': memory_repr.detach().cpu(),         # 规整后
                'raw_x': x.detach().cpu(),
                'cos_sim': cos_sim.detach().cpu()  
            }

        return final_residual, total_distill_loss, distill_stats