import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

def interpolate(args, pred):
    
    if hasattr(args, 'start_time') and args.start_time:
        start_time = pd.Timestamp(args.start_time)
    else:
        start_time = pd.Timestamp.now()  # 或者使用默认起始时间
        interval = '10min'
        start_time = start_time.round(interval)
    
    # 使用 to_offset 处理频率字符串
    try:
        # 处理常见的频率别名
        freq_alias_map = {
            's': 'S',  # secondly
            't': 'T',  # minutely (注意：pandas中使用'T'表示分钟)
            'h': 'H',  # hourly
            'd': 'D',  # daily
            'b': 'B',  # business days
            'w': 'W',  # weekly
            'm': 'MS', # monthly start (注意：'M'是月末，'MS'是月初)
        }
        
        if args.freq in freq_alias_map:
            freq_str = freq_alias_map[args.freq]
        else:
            freq_str = args.freq
        
        # 转换为 pandas 频率对象
        original_offset = pd.tseries.frequencies.to_offset(freq_str)
        
        # 创建原始时间序列
        original_index = pd.date_range(
            start=start_time, 
            periods=args.pred_len + 1, 
            freq=original_offset
        )
        
    except Exception as e:
        
        supported_freq_msg = f"""
        Unsupported frequency {freq_str}
        The following frequencies are supported:
            Y   - yearly
                alias: A
            M   - monthly
            W   - weekly
            D   - daily
            B   - business days
            H   - hourly
            T   - minutely
                alias: min
            S   - secondly
        """
        raise RuntimeError(supported_freq_msg)
    
    # 创建目标频率（10分钟）
    target_offset = pd.tseries.frequencies.to_offset('10T')  # '10T' 表示10分钟
    
    # 转换为DataFrame进行插值
    delta = pred[-1] - pred[-2]
    fill_rows = pred[-1] + delta * np.arange(1, 1+1).reshape(-1,1)
    pred = np.vstack([pred, fill_rows])
    
    pred_df = pd.DataFrame(pred, index=original_index)
    
    # 重新采样到10分钟频率
    # 检查是否需要先升采样
    
    if original_offset >= target_offset:
        # 原始频率 >= 10分钟，需要先降采样或保持
        print(f"Original frequency ({original_offset}) is coarser or equal to target (10min).")
    
        # 根据数据类型选择合适的插值方法
        interpolate_method = getattr(args, 'interpolate_method', 'linear')
        if interpolate_method == 'linear':
            pred_df_resampled = pred_df.resample(target_offset).interpolate(method='linear')
        elif interpolate_method == 'time':
            pred_df_resampled = pred_df.resample(target_offset).interpolate(method='time')
        elif interpolate_method == 'spline':
            pred_df_resampled = pred_df.resample(target_offset).interpolate(method='spline', order=3)
        elif interpolate_method == 'nearest':
            pred_df_resampled = pred_df.resample(target_offset).interpolate(method='nearest')
        elif interpolate_method == 'polynomial':
            pred_df_resampled = pred_df.resample(target_offset).interpolate(method='polynomial', order=3)
        else:
            # 默认使用线性插值
            pred_df_resampled = pred_df.resample(target_offset).interpolate(method='linear')
    else:
        print(f"Original frequency ({original_offset}) is finer than target (10min). Downsampling.")
        pred_df_resampled = pred_df
        

    # 如果需要填充边缘值
    if getattr(args, 'fill_edges', False):
        pred_df_resampled = pred_df_resampled.ffill().bfill()
        
    pred_df_resampled = pred_df_resampled[:-1]
        
    
    # 转换回numpy数组
    pred = pred_df_resampled.values
    
    return pred
    
    # # 如果需要保持原始形状（如果插值改变了数据点数量）
    # if pred.shape[0] != args.pred_len:
    #     print(f"Warning: After interpolation, shape changed from {args.pred_len} to {pred.shape[0]} points")
    #     # 如果需要截断到原始长度
    #     if getattr(args, 'truncate_to_original', False) and pred.shape[0] > args.pred_len:
    #         pred = pred[:args.pred_len]