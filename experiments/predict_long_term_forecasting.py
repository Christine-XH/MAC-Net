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
from utils.tools import MaxErrorConstrainedLoss, ADAP_PhysicalLoss


def get_gpu_memory_info(gpu_id=0):
    """
    获取 GPU 显存使用情况
    返回：当前占用(GB)、剩余(GB)、总容量(GB)、峰值(GB)
    """
    if not torch.cuda.is_available():
        return (0.0, 0.0, 0.0, 0.0)
    
    # 清除缓存（避免缓存影响读数）
    torch.cuda.empty_cache()
    # 获取显存字节数
    total = torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3  # 转 KB
    used = torch.cuda.memory_allocated(gpu_id) / 1024**3
    free = total - used
    # 获取峰值显存（训练过程中最大占用）
    peak = torch.cuda.max_memory_allocated(gpu_id) / 1024**3
    # 重置峰值统计（下一轮重新计算）
    torch.cuda.reset_peak_memory_stats(gpu_id)
    return (used, free, total, peak)

class Predict_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Predict_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model_name].Model(self.args).float()

        if self.args.use_gpu and self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
            
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total number of trainable parameters: {total_params}")
        
        return model

    def _get_data(self, flag, data = None, scale_path = None):
        data_set, data_loader = data_provider(self.args, flag, data = data, scale_path=scale_path)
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
    
    def predict(self, history_data, load=True, load_path = None, scale_path = None):
        pred_data, pred_loader = self._get_data(flag='pred_new', data = history_data, scale_path=scale_path)

        if load_path:
            self.model.load_state_dict(self._safe_torch_load(load_path))

        preds = []

        self.model.eval()
                
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                
                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            # outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            if 'SFMamba' in self.args.model_name or 'PathFormer' in self.args.model_name:
                                outputs = self.model(batch_x)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            if 'SFMamba' in self.args.model_name or 'PathFormer' in self.args.model_name:
                                outputs = self.model(batch_x)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        if 'SFMamba' in self.args.model_name or 'PathFormer' in self.args.model_name:
                            outputs = self.model(batch_x)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        if 'SFMamba' in self.args.model_name or 'PathFormer' in self.args.model_name:
                            outputs = self.model(batch_x)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                outputs = outputs.detach().cpu().numpy()
                if pred_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = pred_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                
                if self.args.features == 'MS':
                    f_dim = -1
                else:
                    f_dim = 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]

                preds.append(outputs)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        return preds
    