import os

import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

plt.switch_backend('agg')


class ADAP_PhysicalLoss(nn.Module):
    """
    Adaptive Density-Aware Physical Loss (ADAP-Loss)
    适合投稿的海洋气象专用损失函数。
    特点：
    1. 引入了强度敏感的指数加权 (Intensity-Sensitive Exponential Weighting)
    2. 采用 Log-Cosh 算子保证梯度鲁棒性
    3. 自适应物理分级平滑
    """
    def __init__(self, mean_t, scale_t, u_idx, v_idx, wave_idx, 
                 gamma=2.0, alpha=1.5, wind_tau=3.4, wave_tau=0.5):
        super().__init__()
        self.register_buffer('mean_t', mean_t)
        self.register_buffer('scale_t', scale_t)
        self.u_idx, self.v_idx, self.wave_idx = u_idx, v_idx, wave_idx
        
        # 超参数设置
        self.gamma = gamma  # 强度聚焦指数 (越高越关注极端事件)
        self.alpha = alpha  # 基础加权系数
        self.wind_tau = wind_tau  # 物理参考阈值
        self.wave_tau = wave_tau

    def log_cosh_loss(self, pred, target):
        # Log-Cosh 具有 MSE 的平滑性，同时对离群点更鲁棒
        return torch.log(torch.cosh(pred - target + 1e-9))

    def forward(self, preds, targets):
        # 1. 基础 Loss 矩阵 (计算 Log-Cosh 误差)
        diff_matrix = self.log_cosh_loss(preds, targets)
        
        with torch.no_grad():
            # 2. 物理量还原
            t_real = targets * self.scale_t + self.mean_t
            
            # 3. 计算物理强度 (Intensity)
            # 风速强度
            ws_true = torch.sqrt(t_real[..., self.u_idx]**2 + t_real[..., self.v_idx]**2)
            # 浪高强度
            wave_true = t_real[..., self.wave_idx]

            # 4. 构建自适应强度权重 (Intensity-Aware Weights)
            # 数学逻辑：w = (1 + (v / tau)^gamma)
            # 这使得权重随物理强度的增加呈非线性指数级增长，比 Sigmoid 更具有“防御性”
            w_weight = 1.0 + self.alpha * torch.pow(ws_true / (self.wind_tau + 1e-5), self.gamma)
            s_weight = 1.0 + self.alpha * torch.pow(wave_true / (self.wave_tau + 1e-5), self.gamma)

            # 5. 极值裁剪 (防止权重过大导致训练不稳定)
            w_weight = torch.clamp(w_weight, 0.5, 10.0)
            s_weight = torch.clamp(s_weight, 0.5, 10.0)

        # 6. 应用自适应权重
        weighted_loss = diff_matrix.clone()
        weighted_loss[..., self.u_idx] *= w_weight
        weighted_loss[..., self.v_idx] *= w_weight
        weighted_loss[..., self.wave_idx] *= s_weight
        
        return weighted_loss.mean()

class PS_loss(nn.Module):
    
    def __init__(self, model=None, patch_len_threshold=32, ps_lambda=1.0):
        super(PS_loss, self).__init__()
        self.patch_len_threshold = patch_len_threshold
        self.kl_loss = nn.KLDivLoss(reduction='none')
        self.ps_lambda = ps_lambda
        # self.model = model
        # 获取真正的模型参数（兼容DataParallel）
        self.model = model.module if hasattr(model, 'module') else model
    def create_patches(self, x, patch_len, stride):
        
        x = x.permute(0, 2, 1) # [B, C, L] -> [B, L, C]
        B, C, L = x.shape
        
        num_patches = (L - patch_len) // stride + 1
        patches = x.unfold(2, patch_len, stride)
        patches = patches.reshape(B, C, num_patches, patch_len)
        
        return patches

    def fouriour_based_adaptive_patching(self, true, pred):

        # Get patch length an stride
        true_fft = torch.fft.rfft(true, dim=1)
        frequency_list = torch.abs(true_fft).mean(0).mean(-1)
        frequency_list[:1] = 0.0
        top_index = torch.argmax(frequency_list)
        period = (true.shape[1] // top_index)
        patch_len = min(period // 2, self.patch_len_threshold)
        stride = patch_len // 2
        
        # Patching
        true_patch = self.create_patches(true, patch_len, stride=stride)
        pred_patch = self.create_patches(pred, patch_len, stride=stride)

        return true_patch, pred_patch
    
    def patch_wise_structural_loss(self, true_patch, pred_patch):
        
        # Calculate mean
        true_patch_mean = torch.mean(true_patch, dim=-1, keepdim=True)
        pred_patch_mean = torch.mean(pred_patch, dim=-1, keepdim=True)
        
        # Calculate variance and standard deviation
        true_patch_var = torch.var(true_patch, dim=-1, keepdim=True, unbiased=False)
        pred_patch_var = torch.var(pred_patch, dim=-1, keepdim=True, unbiased=False)
        true_patch_std = torch.sqrt(true_patch_var)
        pred_patch_std = torch.sqrt(pred_patch_var)
        
        # Calculate Covariance
        true_pred_patch_cov = torch.mean((true_patch - true_patch_mean) * (pred_patch - pred_patch_mean), dim=-1, keepdim=True)
        
        # 1. Calculate linear correlation loss
        patch_linear_corr = (true_pred_patch_cov + 1e-5) / (true_patch_std * pred_patch_std + 1e-5)
        linear_corr_loss = (1.0 - patch_linear_corr).mean()

        # 2. Calculate variance
        true_patch_softmax = torch.softmax(true_patch, dim=-1)
        pred_patch_softmax = torch.log_softmax(pred_patch, dim=-1)
        var_loss = self.kl_loss(pred_patch_softmax, true_patch_softmax).sum(dim=-1).mean()
        
        # 3. Mean loss
        mean_loss = torch.abs(true_patch_mean - pred_patch_mean).mean()
        
        return linear_corr_loss, var_loss, mean_loss

    def ps_loss(self, true, pred):

        # Fourior based adaptive patching
        true_patch, pred_patch = self.fouriour_based_adaptive_patching(true, pred)
        
        # Pacth-wise structural loss
        corr_loss, var_loss, mean_loss = self.patch_wise_structural_loss(true_patch, pred_patch)
        
        # Gradient based dynamic weighting
        alpha, beta, gamma = self.gradient_based_dynamic_weighting(true, pred, corr_loss, var_loss, mean_loss)

        # Final PS loss
        ps_loss = alpha * corr_loss + beta * var_loss + gamma * mean_loss
        
        return ps_loss
    
    def gradient_based_dynamic_weighting(self, true, pred, corr_loss, var_loss, mean_loss):
        
        true = true.permute(0, 2, 1)
        pred = pred.permute(0, 2, 1)
        true_mean = torch.mean(true, dim=-1, keepdim=True)
        pred_mean = torch.mean(pred, dim=-1, keepdim=True)
        true_var = torch.var(true, dim=-1, keepdim=True, unbiased=False)
        pred_var = torch.var(pred, dim=-1, keepdim=True, unbiased=False)
        true_std = torch.sqrt(true_var)
        pred_std = torch.sqrt(pred_var)
        true_pred_cov = torch.mean((true - true_mean) * (pred - pred_mean), dim=-1, keepdim=True)
        linear_sim = (true_pred_cov + 1e-5) / (true_std * pred_std + 1e-5)
        linear_sim = (1.0 + linear_sim) * 0.5
        var_sim = (2*true_std*pred_std + 1e-5) / (true_var + pred_var + 1e-5)
   
        # Gradiant based dynamic weighting
        corr_gradient = torch.autograd.grad(corr_loss, self.model.projector.parameters(), create_graph=True)[0]
        var_gradient = torch.autograd.grad(var_loss, self.model.projector.parameters(), create_graph=True)[0]
        mean_gradient = torch.autograd.grad(mean_loss, self.model.projector.parameters(), create_graph=True)[0]
        gradiant_avg = (corr_gradient + var_gradient + mean_gradient) / 3.0

        aplha = gradiant_avg.norm().detach() / corr_gradient.norm().detach()
        beta =  gradiant_avg.norm().detach() /  var_gradient.norm().detach()
        gamma = gradiant_avg.norm().detach() / mean_gradient.norm().detach()
        gamma = gamma * torch.mean(linear_sim*var_sim).detach()
        
        return aplha, beta, gamma

    def forward(self, true, pred):
        return self.ps_loss(true, pred)
    
class MaxErrorConstrainedLoss(nn.Module):
    """
    Mean error + hinge penalty for exceedance beyond epsilon.

    L = base_loss(e) + lam * mean( max(0, |e| - eps)^p )
    base_loss: Huber (smooth L1) by default; can switch to MAE.
    """
    def __init__(
        self,
        eps: float = 0.1,          # 允许误差阈值（按你的单位：m 或 cm，务必一致）
        lam: float = 1.0,          # 超阈值惩罚强度
        p: int = 2,                # 1 or 2: hinge penalty power
        base: str = "huber",       # "huber" or "mae" or "mse"
        huber_delta: float = 1.0,  # Huber 的 delta（同单位）
        reduction: str = "mean"    # "mean" | "sum" | "none"
    ):
        super().__init__()
        if p not in (1, 2):
            raise ValueError("p must be 1 or 2")
        if base not in ("huber", "mae","mse"):
            raise ValueError("base must be 'huber' or 'mae' or 'mse'")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be 'mean', 'sum', or 'none'")

        self.eps = float(eps)
        self.lam = float(lam)
        self.p = int(p)
        self.base = base
        self.huber_delta = float(huber_delta)
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: Optional[torch.Tensor] = None):
        """
        pred/target: any shape, will be aligned by pred.view_as(target).
        weight (optional): same shape as target (or broadcastable), for weighted training.
        """
        pred = pred.view_as(target)
        err = pred - target  # e_t

        # ---- base loss ----
        if self.base == "huber":
            # SmoothL1Loss is Huber; beta is delta in newer PyTorch versions
            # For compatibility across versions:
            base_loss = F.smooth_l1_loss(err, torch.zeros_like(err), beta=self.huber_delta, reduction="none")
        elif self.base == "mae":  # "mae"
            base_loss = err.abs()
        else:
            base_loss = F.mse_loss(pred, target, reduction="none")

        # ---- hinge exceedance penalty: max(0, |e| - eps)^p ----
        exceed = (err.abs() - self.eps).clamp_min(0.0)
        penalty = exceed if self.p == 1 else exceed.pow(2)

        # ---- optional weighting (e.g., tide turning points) ----
        if weight is not None:
            # weight should be broadcastable to target shape
            base_loss = base_loss * weight
            penalty = penalty * weight

        loss = base_loss + self.lam * penalty

        # ---- reduction ----
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss
def adjust_learning_rate(optimizer, epoch, args):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == 'type3':
        lr_adjust = {
            1: 1e-6, 2: 5e-7, 3: 1e-7, 4: 5e-8, 5: 1e-8,
            6: 1e-8, 8: 5e-9, 10: 1e-9
        }
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler():
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


class _PCGradWrap:
    """PCGrad 包装对象：记录 pred/true，backward 时按任务(变量)分别求梯度并做冲突投影。"""
    def __init__(self, pred, true, model):
        self.pred = pred
        self.true = true
        self.model = model
        self._mse = F.mse_loss(pred, true)

    def item(self):
        return self._mse.item()

    def backward(self, **kwargs):
        params = [p for p in self.model.parameters() if p.requires_grad and p.grad is not None or (p.requires_grad)]
        params = [p for p in self.model.parameters() if p.requires_grad]
        num_tasks = self.pred.shape[-1]
        # 每个任务的梯度列表（每个元素是该任务在所有参数上的梯度list）
        task_grads = []
        for c in range(num_tasks):
            self.model.zero_grad()
            lc = F.mse_loss(self.pred[..., c], self.true[..., c])
            lc.backward(retain_graph=True)
            task_grads.append([(p.grad.clone() if p.grad is not None else torch.zeros_like(p)) for p in params])
        # PCGrad：逐参数、逐任务做冲突投影
        new_grads = [torch.zeros_like(p) for p in params]
        for pi, p in enumerate(params):
            gs = [task_grads[t][pi].reshape(-1) for t in range(num_tasks)]
            projected = []
            for i in range(num_tasks):
                g = gs[i].clone()
                for j in range(num_tasks):
                    if i == j:
                        continue
                    dot = torch.dot(g, gs[j])
                    if dot < 0:
                        g = g - dot / (gs[j].norm() ** 2 + 1e-12) * gs[j]
                projected.append(g)
            agg = torch.stack(projected, dim=0).sum(dim=0) / num_tasks
            new_grads[pi] = agg.reshape_as(p)
        for p, g in zip(params, new_grads):
            p.grad = g


class PCGradLoss(nn.Module):
    """PCGrad 多任务损失：forward 返回 _PCGradWrap，由训练循环调用其 backward。"""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pred, true):
        return _PCGradWrap(pred, true, self.model)


def visual(true, preds=None, name='./pic/test.pdf'):
    """
    Results visualization
    """
    plt.figure()
    plt.plot(true, label='GroundTruth', linewidth=2)
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')


def adjustment(gt, pred):
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, 0, -1):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return gt, pred


def cal_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)


def test_params_flop(model,x_shape):
    """
    If you want to thest former's flop, you need to give default value to inputs in model.forward(), the following code can only pass one argument to forward()
    """
    model_params = 0
    for parameter in model.parameters():
        model_params += parameter.numel()
        print('INFO: Trainable parameter count: {:.2f}M'.format(model_params / 1000000.0))
    from ptflops import get_model_complexity_info
    with torch.cuda.device(0):
        macs, params = get_model_complexity_info(model.cuda(), x_shape, as_strings=True, print_per_layer_stat=True)
        # print('Flops:' + flops)
        # print('Params:' + params)
        print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
        print('{:<30}  {:<8}'.format('Number of parameters: ', params))

