import pandas as pd
import numpy as np
from scipy import optimize  # 必须导入optimize模块，且放在函数外（推荐）
def tidal_harmonic_fill(series, time_index, tide_period='12h25min'):
    """
    使用潮汐谐波模型（M2分潮为主）填充潮汐水位数据的缺失值
    返回:
        pandas.Series - 填充后的潮汐水位数据
    """
    # 输入校验
    if not isinstance(time_index, pd.DatetimeIndex):
        raise ValueError("time_index必须是pandas.DatetimeIndex类型，请检查输入！")
    if len(series) != len(time_index):
        raise ValueError("series和time_index的长度必须一致！")
    if series.notna().sum() < 3:  # 至少需要3个有效数据点才能拟合
        print("有效数据点不足，无法拟合潮汐模型，返回原数据")
        return series.copy()
    
    # 提取已知数据点
    known_mask = series.notna()
    known_times = time_index[known_mask]
    known_values = series[known_mask].values  # 转换为numpy数组，提升拟合效率
    
    # 将时间转换为数值（小时为单位），基于第一个有效时间点
    time_hours = (known_times - known_times.min()).total_seconds() / 3600.0
    
    # 根据潮汐周期确定角频率（M2分潮实际周期为12.42小时，对应12h25min）
    if tide_period == '12h25min':
        omega = 2 * np.pi / 12.42  # M2分潮角频率（rad/h）
    else:
        raise NotImplementedError(f"暂不支持{tide_period}周期，请使用'12h25min'")
    
    # 定义潮汐谐波模型（M2分量）
    def tidal_model(t, A, phi, mean_level):
        """
        潮汐谐波模型：水位 = 平均水位 + 振幅 × sin(角频率×时间 + 相位)
        t: 时间（小时）
        A: 振幅
        phi: 相位（弧度）
        mean_level: 平均水位
        """
        return mean_level + A * np.sin(omega * t + phi)
    
    # 拟合潮汐模型参数
    try:
        # 初始值：振幅=1，相位=0，平均水位=已知值的均值
        p0 = [1.0, 0.0, np.mean(known_values)]
        params, _ = optimize.curve_fit(
            tidal_model, 
            time_hours, 
            known_values, 
            p0=p0,
            maxfev=5000  # 增加最大迭代次数，提升拟合成功率
        )
        
        # 对所有时间点预测
        all_time_hours = (time_index - known_times.min()).total_seconds() / 3600.0
        predicted = tidal_model(all_time_hours, *params)
        
        # 填充缺失值
        filled_series = series.copy()
        filled_series[~known_mask] = predicted[~known_mask]
        
        print("潮汐谐波模型填充完成")
        return filled_series
        
    except RuntimeError as e:
        print(f"模型拟合失败（参数优化未收敛）: {e}，返回原数据")
        return series.copy()
    except Exception as e:
        print(f"潮汐模型填充异常: {e}，返回原数据")
        return series.copy()