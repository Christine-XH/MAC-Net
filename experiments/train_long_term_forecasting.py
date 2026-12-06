from data_provider.data_factory import data_provider
# from experiments.exp_sfmamba import Exp_Basic
from experiments.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric, metrics_indivisual
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
from itertools import chain  
import pickle
from utils.tools import MaxErrorConstrainedLoss, PS_loss, ADAP_PhysicalLoss, PCGradLoss

warnings.filterwarnings('ignore')
    
class Train_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Train_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        
        if self.args.model_name in ('CAC_net', 'CAC_net_without_VarProjector', 'CAC_net_without_VarInteraction', 'CAC_net_DirectedMoE'):
            model = self.model_dict[self.args.model_name](self.args).float()
        else:
            model = self.model_dict[self.args.model_name].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag, data = None, scale_path=None):
        data_set, data_loader = data_provider(self.args, flag, data=data, scale_path=scale_path)
        return data_set, data_loader

    def _safe_torch_load(self, ckpt_path):
        if self.args.use_gpu and torch.cuda.is_available():
            target_device = self.device
            if target_device.type == 'cuda':
                target_idx = target_device.index if target_device.index is not None else 0
                if target_idx >= torch.cuda.device_count():
                    target_device = torch.device('cuda:0')
            try:
                return torch.load(ckpt_path, map_location=target_device, weights_only=True)
            except TypeError:
                return torch.load(ckpt_path, map_location=target_device)
        try:
            return torch.load(ckpt_path, map_location='cpu', weights_only=True)
        except TypeError:
            return torch.load(ckpt_path, map_location='cpu')

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate,
                                weight_decay=getattr(self.args, 'weight_decay', 0.0))
        
        #params = chain(self.model.parameters(), self.criterion.parameters())
        #model_optim = optim.Adam(params, lr=self.args.learning_rate)
        return model_optim

    # 【修改1】增加 train_data 参数，用于提取归一化参数并初始化你的自定义 Loss
    def _select_criterion(self, train_data=None):
        
        # 单变量预测使用简单的 L1 Loss
        if len(train_data.scaler.mean_) == 1 or self.args.features == 'S':
            criterion = nn.L1Loss()
        elif self.args.loss == "MSE":
            criterion = nn.MSELoss()
        elif self.args.loss == "MaxErrorConstrainedLoss":
            criterion = MaxErrorConstrainedLoss(eps=0.1, lam=1.0, p=2, base="mse", huber_delta=0.05, reduction='mean')
        elif self.args.loss == "PCGrad":
            criterion = PCGradLoss(model=self.model)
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
                gamma=self.args.gamma
            )
        else:
            # 兜底操作，如果没传 train_data，则使用普通 L1 或 MSE
            criterion = nn.L1Loss()
        
        return criterion
    
    # def _select_criterion(self):
    #     # criterion = nn.MSELoss()
    #     if self.args.loss == "MSE":
    #         criterion = nn.MSELoss()
    #     else:
    #         criterion = MaxErrorConstrainedLoss(eps=0.1, lam=1.0, p=2, base="mse", huber_delta=0.05, reduction='mean')
    #     # self.criterion = criterion  
    #     # criterion = PS_loss(model = self.model, patch_len_threshold=26, ps_lambda=1.0)
    #     return criterion
    
    
    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            if self.args.model_name=='PathFormer':
                                outputs, balance_loss = self.model(batch_x)[0]
                            elif 'SFMamba' in self.args.model_name:
                                outputs = self.model(batch_x)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            if self.args.model_name=='PathFormer':
                                outputs, balance_loss = self.model(batch_x)
                            elif 'SFMamba' in self.args.model_name:
                                outputs = self.model(batch_x)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        if self.args.model_name=='PathFormer':
                            outputs, balance_loss = self.model(batch_x)[0]
                        elif 'SFMamba' in self.args.model_name:
                            outputs = self.model(batch_x)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        if self.args.model_name=='PathFormer':
                            outputs, balance_loss = self.model(batch_x)
                        elif 'SFMamba' in self.args.model_name:
                            outputs = self.model(batch_x)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                            
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                loss = criterion(outputs, batch_y)

                total_loss.append(loss)

        total_loss = np.mean([l.item() for l in total_loss])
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

        # 【修改2】将 train_data 传给 select_criterion
        criterion = self._select_criterion(train_data=train_data)
        # criterion = self._select_criterion()
        model_optim = self._select_optimizer()
        

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)

                batch_y = batch_y.float().to(self.device)
                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            if self.args.model_name=='PathFormer':
                                outputs, balance_loss = self.model(batch_x)[0]
                            elif 'SFMamba' in self.args.model_name:
                                outputs = self.model(batch_x)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            if self.args.model_name=='PathFormer':
                                outputs, balance_loss = self.model(batch_x)
                            elif 'SFMamba' in self.args.model_name:
                                outputs = self.model(batch_x)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        
                        if self.args.model_name=='PathFormer':
                            loss += balance_loss
                        if self.args.model_name == 'CAC_net_DirectedMoE':
                            _m = self.model.module if hasattr(self.model, 'module') else self.model
                            if _m.aux_loss is not None:
                                loss = loss + _m.aux_loss
                        train_loss.append(loss.item())
                else:
                    if self.args.output_attention:
                        if self.args.model_name=='PathFormer':
                            outputs, balance_loss = self.model(batch_x)[0]
                        elif 'SFMamba' in self.args.model_name:
                            outputs = self.model(batch_x)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        if self.args.model_name=='PathFormer':
                            outputs, balance_loss = self.model(batch_x)
                        elif 'SFMamba' in self.args.model_name:
                            outputs = self.model(batch_x)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    loss = criterion(outputs, batch_y)
                    
                    if self.args.model_name=='PathFormer':
                        loss += balance_loss
                    if self.args.model_name == 'CAC_net_DirectedMoE':
                        _m = self.model.module if hasattr(self.model, 'module') else self.model
                        if _m.aux_loss is not None:
                            loss = loss + _m.aux_loss
                        
                    # ps_loss = PS_loss(model = self.model, patch_len_threshold=26, ps_lambda=1.0)
                    # loss += ps_loss(outputs, batch_y) * ps_loss.ps_lambda
                    train_loss.append(loss.item())

                # if (i + 1) % 1000 == 0:
                #     print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                #     speed = (time.time() - time_now) / iter_count
                #     left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                #     print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                #     iter_count = 0
                #     time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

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

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(self._safe_torch_load(best_model_path))

        return self.model

    def test(self, model_id, test=0):
        test_data, test_loader = self._get_data(flag='test', data=None, scale_path=None)
        if test:
            print('loading model')
            self.model.load_state_dict(
                self._safe_torch_load(os.path.join(self.args.checkpoints + model_id, 'checkpoint.pth'))
            )

        preds = []
        trues = []
        

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            if self.args.model_name=='PathFormer':
                                outputs, balance_loss = self.model(batch_x)[0]
                            elif 'SFMamba' in self.args.model_name:
                                outputs = self.model(batch_x)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            if self.args.model_name=='PathFormer':
                                outputs, balance_loss = self.model(batch_x)
                            elif 'SFMamba' in self.args.model_name:
                                outputs = self.model(batch_x)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        if self.args.model_name=='PathFormer':
                            outputs, balance_loss = self.model(batch_x)[0]
                        elif 'SFMamba' in self.args.model_name:
                            outputs = self.model(batch_x)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                    else:
                        if self.args.model_name=='PathFormer':
                            outputs, balance_loss = self.model(batch_x)
                        elif 'SFMamba' in self.args.model_name:
                            outputs = self.model(batch_x)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                            
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                    shape = batch_y.shape
                    batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(shape)  

                # 
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]


                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                
        preds = np.array(preds)
        trues = np.array(trues)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        if len(test_data.scaler.mean_) != 1 and self.args.features != 'S' and self.args.loss != 'MSE':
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
            
            
        if self.args.metric_individual:
            mae, mse, rmse, mape, mspe = metrics_indivisual(preds, trues)
        else:
            mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, rmse:{}'.format(mse, mae, rmse))
        
        # result save
        folder_path = './results/' + model_id + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        f = open("result_long_term_forecast.txt", 'a')
        f.write(model_id + "  \n")
        f.write('mse:{}, mae:{}, rmse:{}'.format(mse, mae, rmse))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        return
