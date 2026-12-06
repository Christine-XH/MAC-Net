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
# 2. Engram 核心模块
# ==========================================
class PatchHasher(nn.Module):
    """LSH 投影：将连续特征向量转为整形 input_ids"""
    def __init__(self, d_model, n_bits=16):
        super().__init__()
        self.n_bits = n_bits
        self.proj = nn.Parameter(torch.randn(d_model, n_bits), requires_grad=False)
        self.powers = nn.Parameter(2**torch.arange(n_bits), requires_grad=False)

        # layernorm
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: [bs * n_vars, patch_nums, d_model]
        # 1. 归一化：将特征中心化并缩放，这是解决哈希分布极度不均的关键
        x = self.norm(x) 
        
        # 2. 投影：投影后的值会围绕 0 均匀分布
        projected = x @ self.proj 
        
        # 3. 离散化
        binary_code = projected > 0
        patch_ids = (binary_code.int() * self.powers).sum(dim=-1)
        
        return patch_ids.long() # [bs * n_vars, patch_nums]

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
    重构版 TS-Memory 蒸馏器 (无特权信息版)
    【终极修复日志】: 
    引入了「动态尺度归一化博弈 (Normalized Game)」，彻底抹平量级鸿沟。
    数学上严格保证了根据熵值自适应激活，告别 0.00% 模式坍塌。
    """
    def __init__(self, layer_id, configs, d_model):
        super().__init__()
        self.configs = configs
        self.lambda_anchor = getattr(configs, 'lambda_anchor', 0.1)
        
        # 基础组件
        self.hasher = PatchHasher(d_model, n_bits=configs.lsh_n_bits)
        self.engram_wrapper = EngramLayerWrapper(layer_id=layer_id, configs=configs)
        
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

        # # ==========================================
        # # 后验置信度评估器
        # # ==========================================
        # self.confidence_proj = nn.Sequential(
        #     nn.Linear(d_model * 2, d_model // 2),
        #     nn.SiLU(),
        #     nn.Linear(d_model // 2, 1),
        #     nn.Sigmoid()
        # )

        # ==========================================
        # 基于几何相似度的后验置信度评估器
        # ==========================================
        # 引入可学习的温度系数，用于调节相似度映射到 [0, 1] 时的陡峭程度
        # 初始值设为 5.0，使得正相似度更容易激配置信度
        self.conf_temperature = nn.Parameter(torch.tensor(5.0))
        # 偏置项，用于控制基础的相似度及格线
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
        memory_repr = self.engram_wrapper(x, patch_ids) 
        
        # --- 步骤 3: 特征映射投射 ---
        pred_residual = self.evo_projector(memory_repr)

        # # --- 步骤 4: 后验置信度评估 ---
        # conf_input = torch.cat([x, memory_repr], dim=-1)
        # conf_score = self.confidence_proj(conf_input).squeeze(-1) 

        # --- 步骤 4: 几何后验置信度评估 (Posterior Manifold Alignment) ---
        # 1. 计算输入 x 与提取的记忆原型 memory_repr 在隐空间中的余弦相似度 [-1, 1]
        cos_sim = F.cosine_similarity(x, memory_repr, dim=-1)
        
        # 2. 将相似度映射为连续的置信度分数 [0, 1]
        # 温度系数放大差异，bias 控制及格线。只有方向高度一致的原型才能获得高置信度
        conf_score = torch.sigmoid(cos_sim * self.conf_temperature + self.conf_bias)        

        # ==========================================================
        # --- 步骤 5: 动态尺度归一化博弈 (Normalized Game-Theoretic Routing) ---
        # ==========================================================
        
        # 1. 真实的绝对误差项 (保留 patch_nums 维度)
        codebook_loss = F.mse_loss(memory_repr, x.detach(), reduction='none').mean(dim=-1)
        commitment_loss = F.mse_loss(memory_repr.detach(), x, reduction='none').mean(dim=-1)
        l_recon_all = codebook_loss + 0.25 * commitment_loss  # [B_nvar, patch_nums]
        anchor_loss_all = (pred_residual ** 2).mean(dim=-1)   # [B_nvar, patch_nums]

        # 2. 动态尺度归一化 (核心！强行把两者的均值拉平到 1.0，抹平量级鸿沟)
        norm_recon = l_recon_all.detach() / (l_recon_all.detach().mean() + 1e-6)
        norm_anchor = anchor_loss_all.detach() / (anchor_loss_all.detach().mean() + 1e-6)
        
        if patch_entropies is None:
            patch_entropies = torch.ones_like(norm_recon) * 0.5
            
        # 3. 物理先验引导的博弈惩罚
        # 当熵高(如0.9)时，penalty_open极小(0.1)，penalty_close极大(0.9) -> 迫使网络选 1 (开启)
        # 当熵低(如0.1)时，penalty_open极大(0.9)，penalty_close极小(0.1) -> 迫使网络选 0 (截断)
        penalty_open = norm_recon * (1.0 - patch_entropies.detach())
        penalty_close = norm_anchor * patch_entropies.detach()

        # 4. 路由器的专属梯度目标 (严格零和博弈)
        router_loss = (keep_mask * penalty_open + (1.0 - keep_mask) * penalty_close).mean()

        # 5. 字典与推演层的真实物理目标 (只对相应的动作施加真实的绝对误差惩罚)
        # 这里的 keep_mask 必须 .detach()，防止底层参数反过来干扰路由器的决策
        final_recon_loss = (keep_mask.detach() * l_recon_all).mean()
        final_anchor_loss = ((1.0 - keep_mask.detach()) * anchor_loss_all).mean()
        
        total_distill_loss = final_recon_loss + self.lambda_anchor * final_anchor_loss + router_loss

        # --- 步骤 6: 组装最终残差 ---
        final_gate = keep_mask * conf_score 
        final_residual = final_gate.unsqueeze(-1) * pred_residual

        # [收集数据]: 在 is_test 模式下打包数据供外部画图
        distill_stats = None
        if is_test:
            distill_stats = {
                'keep_mask': keep_mask.detach().cpu(),    
                'conf_score': conf_score.detach().cpu(),  
                'memory_repr': memory_repr.detach().cpu(),
                'raw_x': x.detach().cpu(),
                'cos_sim': cos_sim.detach().cpu()  # <--- 【加上这一行！】专门用于画分布图和对比图 
            }

        return final_residual, total_distill_loss, distill_stats

