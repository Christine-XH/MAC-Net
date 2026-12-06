from data_provider.data_factory import data_provider
from experiments.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop
from utils.metrics import metric

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler

import os
import time
import warnings
import matplotlib.pyplot as plt
import pickle

warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F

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
                 gamma=2.0, alpha=1.5, wind_tau=3.4, wave_tau=0.5, topk_ratio=0.05):
        super().__init__()
        self.register_buffer('mean_t', mean_t)
        self.register_buffer('scale_t', scale_t)
        self.u_idx, self.v_idx, self.wave_idx = u_idx, v_idx, wave_idx
        
        # 超参数设置
        self.gamma = gamma  # 强度聚焦指数 (越高越关注极端事件)
        self.alpha = alpha  # 基础加权系数
        self.wind_tau = wind_tau  # 物理参考阈值
        self.wave_tau = wave_tau
        self.topk_ratio = topk_ratio  # top-k 比例，对残差最大的 k 个样本求平均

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
        
        # 7. Top-k 平均：对残差最大的 k 个样本求平均 (k = 总数 * topk_ratio)
        #    比取全局 max 更稳定，比全 mean 更聚焦极端误差
        flat = weighted_loss.flatten()
        k = max(1, int(flat.numel() * self.topk_ratio))
        topk_vals, _ = torch.topk(flat, k)
        return topk_vals.mean()

# ==========================================
# 实验主干类 Exp_Main
# ==========================================
class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

    # def _build_model(self):
    #     model_dict = {
    #         'PathFormer': PathFormer,
    #     }
    #     model = model_dict[self.args.model].Model(self.args).float()

    #     if self.args.use_multi_gpu and self.args.use_gpu:
    #         model = nn.DataParallel(model, device_ids=self.args.device_ids)
    #     return model
    def _build_model(self):
        model = self.model_dict[self.args.model_name].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag, data=None, scale_path=None):
        data_set, data_loader = data_provider(self.args, flag, data=data, scale_path=scale_path)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    # 【修改1】增加 train_data 参数，用于提取归一化参数并初始化你的自定义 Loss
    def _select_criterion(self, train_data=None):

        # w/o损失增强：纯MSE
        if getattr(self.args, 'loss', '') == 'MSE':
            criterion = nn.MSELoss()
            return criterion

        # 单变量预测使用简单的 L1 Loss
        if len(train_data.scaler.mean_) == 1 or self.args.features == 'S':
            criterion = nn.L1Loss()
        elif train_data is not None:
            # 提取 scaler 中的参数，并转为 tensor 放到 GPU 上
            mean_t = torch.tensor(train_data.scaler.mean_, dtype=torch.float32).to(self.device)
            scale_t = torch.tensor(train_data.scaler.scale_, dtype=torch.float32).to(self.device)

            # 【重点修改提示】：请确认 u, v, wave 在你的输出特征(batch_y)中的具体列索引
            # 如果你在 args 里设置了这些参数，就用 getattr 获取；否则在此处直接写死对应的数字。
            u_idx = getattr(self.args, 'u_idx', -1)       # U分量的索引，默认 0
            v_idx = getattr(self.args, 'v_idx', 0)       # V分量的索引，默认 1
            wave_idx = getattr(self.args, 'wave_idx', 3) # 浪高分量的索引，默认 2
            
            wind_thresh = getattr(self.args, 'wind_threshold', 3.4)
            wave_thresh = getattr(self.args, 'wave_threshold', 0.1)

            criterion = ADAP_PhysicalLoss(
                mean_t=mean_t, 
                scale_t=scale_t, 
                u_idx=u_idx, 
                v_idx=v_idx, 
                wave_idx=wave_idx,
                alpha=self.args.alpha,
                gamma=self.args.gamma,
                topk_ratio=getattr(self.args, 'topk_ratio', 0.05)
            )
        else:
            # 兜底操作，如果没传 train_data，则使用普通 L1 或 MSE
            criterion = nn.L1Loss()
        
        
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, locations) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.model_name=='PathFormer':
                            outputs, balance_loss = self.model(batch_x)
                        else:
                            outputs = self.model(batch_x)
                else:
                    if self.args.model_name=='PathFormer':
                        outputs, balance_loss = self.model(batch_x)
                    else:
                        outputs = self.model(batch_x)
                        
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach() # 改为在 GPU 上算 Loss
                true = batch_y.detach() # 改为在 GPU 上算 Loss

                # 验证集也使用同样的 Loss 评估
                loss = criterion(pred, true)
                total_loss.append(loss.mean().item())
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, model_id):
        train_data, train_loader = self._get_data(flag='train', data=None, scale_path=None)
        vali_data, vali_loader = self._get_data(flag='val', data=None, scale_path=None)
        test_data, test_loader = self._get_data(flag='test', data=None, scale_path=None)

        path = os.path.join(self.args.checkpoints, model_id)
        if not os.path.exists(path):
            os.makedirs(path)

        scale_path = os.path.join(path, 'scaler.pkl')
        with open(scale_path, 'wb') as f:
            pickle.dump(train_data.scaler, f)
        f.close()

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        # 【修改2】将 train_data 传给 select_criterion
        criterion = self._select_criterion(train_data=train_data)

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim,
                                            steps_per_epoch=train_steps,
                                            pct_start=self.args.pct_start,
                                            epochs=self.args.train_epochs,
                                            max_lr=self.args.learning_rate)

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, locations) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)

                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.model_name=='PathFormer':
                            outputs, balance_loss = self.model(batch_x)
                        else:
                            outputs = self.model(batch_x)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.mean().item())
                else:
                    if self.args.model_name == 'PathFormer':
                        outputs, balance_loss = self.model(batch_x)
                    else:
                        outputs = self.model(batch_x)
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    
                    # 核心：计算加权 Loss
                    loss = criterion(outputs, batch_y)
                    
                    if self.args.model_name=="PathFormer":
                        loss = loss + balance_loss
                    train_loss.append(loss.mean().item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.mean().item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss.mean()).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.mean().backward()
                    model_optim.step()

                if self.args.lradj == 'TST':
                    adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args, printout=False)
                    scheduler.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != 'TST':
                adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)
            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')

        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        inputx = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, locations) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.model_name=='PathFormer':
                            outputs, balance_loss = self.model(batch_x)
                        else:
                            outputs = self.model(batch_x)
                else:
                    if self.args.model_name == 'PathFormer':
                        outputs, balance_loss = self.model(batch_x)
                    else:
                        outputs = self.model(batch_x)
                f_dim = -1 if self.args.features == 'MS' else 0

                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                pred = outputs  
                true = batch_y  

                preds.append(pred)
                trues.append(true)
                inputx.append(batch_x.detach().cpu().numpy())

                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    inp_flat = input[0, :, :].reshape(-1, input.shape[-1])
                    gt_flat = true[0, :, :].reshape(-1, true.shape[-1])
                    pd_flat = pred[0, :, :].reshape(-1, pred.shape[-1])
                    inp_inv = test_data.scaler.inverse_transform(inp_flat)
                    gt_inv = test_data.scaler.inverse_transform(gt_flat)
                    pd_inv = test_data.scaler.inverse_transform(pd_flat)
                    gt = np.concatenate((inp_inv[:, -1], gt_inv[:, -1]), axis=0)
                    pd = np.concatenate((inp_inv[:, -1], pd_inv[:, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        if self.args.test_flop:
            test_params_flop((batch_x.shape[1], batch_x.shape[2]))
            exit()
        preds = np.array(preds)
        trues = np.array(trues)
        inputx = np.array(inputx)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        inputx = inputx.reshape(-1, inputx.shape[-2], inputx.shape[-1])

        # inverse transform: [total, pred_len, num_features] -> [total*pred_len, num_features]
        total_samples = preds.shape[0]
        num_features = preds.shape[-1]
        preds = preds.reshape(-1, num_features)
        trues = trues.reshape(-1, num_features)
        preds = test_data.scaler.inverse_transform(preds)
        trues = test_data.scaler.inverse_transform(trues)
        preds = preds.reshape(total_samples, -1, num_features)
        trues = trues.reshape(total_samples, -1, num_features)

        # ==========================================
        # 🚀 新增：物理分片评价 (Slicing Test)
        # ==========================================
        # 1. 提取 U, V, Wave 索引 (请确保 args 中定义了这些索引)
        # u_idx, v_idx = self.args.u_idx, self.args.v_idx
        # wave_idx = self.args.wave_idx
        # 使用 getattr 获取属性，如果 args 里没定义，则使用默认值
        # 【重点修改提示】：请确认 u, v, wave 在你的输出特征(batch_y)中的具体列索引
        # 如果你在 args 里设置了这些参数，就用 getattr 获取；否则在此处直接写死对应的数字。
        u_idx = getattr(self.args, 'u_idx', -1)       # U分量的索引，默认 0
        v_idx = getattr(self.args, 'v_idx', 0)       # V分量的索引，默认 1
        wave_idx = getattr(self.args, 'wave_idx', 3) # 浪高分量的索引，默认 2
        
        # 在计算 MSE 之前插入
        print("DEBUG - 前5个样本对比 (还原后):")
        for i in range(5):
            print(f"真值 U: {trues[i, 0, u_idx]:.2f}, V: {trues[i, 0, v_idx]:.2f} | 预测 U: {preds[i, 0, u_idx]:.2f}, V: {preds[i, 0, v_idx]:.2f}")        

        # 2. 计算真值的物理风速: WS = sqrt(U^2 + V^2)
        # trues shape: [total_samples, pred_len, num_features]
        t_ws = np.sqrt(trues[..., u_idx]**2 + trues[..., v_idx]**2)
        t_wave = trues[..., wave_idx]

        # 3. 定义高强度掩码 (以风速 >= 3.4 为界)
        high_mask = t_ws >= 3.4
        low_mask = ~high_mask

        print("\n" + "="*30)
        print("📊 分片评价结果 (Slicing Analysis):")
        
        if np.any(high_mask):
            # 仅针对高风速点计算 MSE
            h_mse = np.mean((preds[high_mask] - trues[high_mask])**2)
            h_mae = np.mean(np.abs(preds[high_mask] - trues[high_mask]))
            h_mape = np.mean(np.abs(np.abs(preds[high_mask] - trues[high_mask]) / trues[high_mask]))
            print(f"🔥 [高强度区 WS >= 3.4]  MSE: {h_mse:.5f} | MAE: {h_mae:.5f} | MAPE: {h_mape:.5f} (样本点: {np.sum(high_mask)})")
        
        if np.any(low_mask):
            # 仅针对低风速点计算 MSE
            l_mse = np.mean((preds[low_mask] - trues[low_mask])**2)
            l_mae = np.mean(np.abs(preds[low_mask] - trues[low_mask]))
            l_mape = np.mean(np.abs(np.abs(preds[low_mask] - trues[low_mask]) / trues[low_mask]))
            print(f"🌊 [低强度区 WS < 3.4]   MSE: {l_mse:.5f} | MAE: {l_mae:.5f} | MAPE: {l_mape:.5f} (样本点: {np.sum(low_mask)})")
        print("="*30 + "\n")

        # ==========================================
        # 🚀 修正版：物理分片评价 (Row-Aligned Analysis)
        # ==========================================
        # 获取索引
        u_idx = getattr(self.args, 'u_idx', -1)
        v_idx = getattr(self.args, 'v_idx', 0)
        wave_idx = getattr(self.args, 'wave_idx', 3)
        
        # 1. 计算每一个样本点的风速 WS [total_samples, pred_len]
        # 只利用 U 和 V 两列进行计算，防止干扰
        t_ws = np.sqrt(trues[..., u_idx]**2 + trues[..., v_idx]**2)

        # 2. 建立掩码 (针对时间步和样本的布尔矩阵)
        high_mask = t_ws >= 3.4
        low_mask = ~high_mask

        # 3. 定义一个内部函数来安全地计算指定列的指标
        def calculate_segmented_metrics(p, t, mask, target_indices, label=""):
            if not np.any(mask):
                return
            
            # 提取符合条件的样本行，且只锁定我们要看的物理列
            # p[mask] 会得到 [选中点数, num_features]
            p_selected = p[mask][:, target_indices]
            t_selected = t[mask][:, target_indices]

            # 计算 MSE 和 MAE
            mse = np.mean((p_selected - t_selected)**2)
            mae = np.mean(np.abs(p_selected - t_selected))
            
            # 计算 MAPE (增加 epsilon 防止除以0)
            epsilon = 1e-5
            mape = np.mean(np.abs(p_selected - t_selected) / (np.abs(t_selected) + epsilon)) * 100
            
            # 分别计算风和浪的指标（如果需要更细的话）
            num_points = np.sum(mask)
            print(f"{label} MSE: {mse:.5f} | MAE: {mae:.5f} | MAPE: {mape:.2f}% (点数: {num_points})")

        print("\n" + "="*50)
        print("📊 物理分片评价 (风速 & 浪高 联合统计)")
        
        # 只需要评估我们要优化的这三个物理列
        target_cols = [u_idx, v_idx, wave_idx]

        if np.any(high_mask):
            calculate_segmented_metrics(preds, trues, high_mask, target_cols, label="🔥 [高强度区 WS >= 3.4]")
        
        if np.any(low_mask):
            calculate_segmented_metrics(preds, trues, low_mask, target_cols, label="🌊 [低强度区 WS < 3.4 ]")
        
        print("="*50 + "\n")


        mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
        print('mse:{}, mae:{}, rse:{}'.format(mse, mae, rse))
        np.save(os.path.join(folder_path, 'pred.npy'), preds)
        np.save(os.path.join(folder_path, 'true.npy'), trues)
        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, rse:{}'.format(mse, mae, rse))
        f.write('\n')
        f.write('\n')
        f.close()
        return

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, locations) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.model_name=='PathFormer':
                            outputs, a_loss = self.model(batch_x)
                        else:
                            outputs = self.model(batch_x)
                else:
                    if self.args.model_name == 'PathFormer':
                        outputs, a_loss = self.model(batch_x)
                    else:
                        outputs = self.model(batch_x)
                pred = outputs.detach().cpu().numpy()
                preds.append(pred)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        return