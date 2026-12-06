'''
Engram模块插入
'''

import math
import torch
import torch.nn as nn
from torch.distributions.normal import Normal
import numpy as np

from layers.Layer import WeightGenerator, CustomLinear
from layers.RevIN import RevIN
from functools import reduce
from operator import mul
# from layers.PatternDistiller_TSMem import PatternDistiller_TSMem

# from layers.PatternDistiller_TSM_GTWIDL import PatternDistiller_TSMem

# from layers.PatternDistiller_TSMem_GTWIDL_v2 import PatternDistiller_TSMem

# from layers.PatternDistiller_TSMem_GTWIDL_v3 import PatternDistiller_TSMem

# from layers.PatternDistiller_TSMem_GTWIDL_v4 import PatternDistiller_TSMem

from layers.PatternDistiller_TSMem_DTW import PatternDistiller_TSMem

# ==========================================
# Pathformer 主干网络 (无缝集成 TS-Memory)
# ==========================================
import math
import torch
import torch.nn as nn
from torch.distributions.normal import Normal
import numpy as np
from layers.AMS_V2 import AMS
from layers.Layer import WeightGenerator, CustomLinear
from layers.RevIN import RevIN
from functools import reduce
from operator import mul

# ==========================================
# Pathformer 主干网络 (支持特定层记忆检索)
# ==========================================
class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.layer_nums = configs.layer_nums  # 设置pathway的层数
        self.num_nodes = configs.num_nodes
        self.pre_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.k = configs.k
        self.num_experts_list = configs.num_experts_list
        self.patch_size_list = configs.patch_size_list
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.residual_connection = configs.residual_connection
        self.revin = configs.revin
        if self.revin:
            self.revin_layer = RevIN(num_features=configs.num_nodes, affine=False, subtract_last=False)

        self.start_fc = nn.Linear(in_features=1, out_features=self.d_model)
        
        self.AMS_lists = nn.ModuleList()
        self.device = torch.device('cuda:{}'.format(configs.gpu))
        self.batch_norm = configs.batch_norm

        for num in range(self.layer_nums):
            self.AMS_lists.append(
                AMS(self.seq_len, self.seq_len, self.num_experts_list[num], self.device, k=self.k,
                    num_nodes=self.num_nodes, patch_size=self.patch_size_list[num], noisy_gating=True,
                    d_model=self.d_model, d_ff=self.d_ff, layer_number=num + 1, residual_connection=self.residual_connection, batch_norm=self.batch_norm))

        # ------------------------------------------------------------------
        # 【核心改进】：根据配置，为特定的层挂载 TS-Memory 记忆检索模块
        # ------------------------------------------------------------------
        # 你可以在参数中传入 memory_layers = [0, 2] 表示在第0层和第2层后使用
        # 如果没有传入，默认在最后一层 (self.layer_nums - 1) 使用
        self.memory_layers = getattr(configs, 'memory_layers', [0]) 
        
        self.ts_memories = nn.ModuleDict()
        for l_idx in self.memory_layers:
            # 必须用 str(l_idx) 作为 ModuleDict 的 key
            self.ts_memories[str(l_idx)] = PatternDistiller_TSMem(
                layer_id=l_idx, 
                configs=configs, 
                d_model=self.d_model
            )

        self.projections = nn.Sequential(
            nn.Linear(self.seq_len * self.d_model, self.pre_len)
        )

    def forward(self, x):
        balance_loss = 0
        
        # 1. 归一化 (RevIN)
        if self.revin:
            x = self.revin_layer(x, 'norm')
            
        # 2. 初始特征映射 -> shape: [Batch, seq_len, num_nodes, d_model]
        out = self.start_fc(x.unsqueeze(-1))
        batch_size = x.shape[0]

        # 3. 混合专家特征提取 + 特定层记忆检索
        for i, layer in enumerate(self.AMS_lists):
            # A. 经过多尺度专家层
            out, aux_loss = layer(out)
            balance_loss += aux_loss

            # B. 【无缝集成点】：判断当前层 i 是否需要进行记忆检索
            if str(i) in self.ts_memories:
                B, L, N, D = out.shape
                
                # 转换维度以适配 TS_Mem: [B * N, L, D]
                mem_input = out.permute(0, 2, 1, 3).reshape(B * N, L, D)
                
                # 执行记忆检索与动态路由
                mem_residual, distill_loss, _ = self.ts_memories[str(i)](mem_input)
                balance_loss += distill_loss
                
                # 还原维度并施加记忆残差 (Memory Residual Connection)
                mem_residual = mem_residual.view(B, N, L, D).permute(0, 2, 1, 3)
                out = out + mem_residual

        # 4. 展平与线性预测
        out = out.permute(0, 2, 1, 3).reshape(batch_size, self.num_nodes, -1)
        out = self.projections(out).transpose(2, 1)

        # 5. 反归一化
        if self.revin:
            out = self.revin_layer(out, 'denorm')

        return out, balance_loss
