import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe


import numpy as np


def rse_(pred, true):
    """计算均方根误差比 (Root Squared Error Ratio)"""
    numerator = np.sqrt(np.sum((true - pred) ** 2, axis=(0, 1)))
    true_mean = true.mean(axis=(0, 1))
    denominator = np.sqrt(np.sum((true - true_mean) ** 2, axis=(0, 1)))
    return numerator / denominator


def correlation_(pred, true):
    """计算相关系数 (Correlation Coefficient)"""
    true_mean = true.mean(axis=(0, 1))
    pred_mean = pred.mean(axis=(0, 1))
    u = np.sum((true - true_mean) * (pred - pred_mean), axis=(0, 1))
    d = np.sqrt(np.sum((true - true_mean) ** 2, axis=(0, 1))) * \
        np.sqrt(np.sum((pred - pred_mean) ** 2, axis=(0, 1)))
    d = np.where(d == 0, 1e-10, d)  # 避免除零错误
    return u / d


def mae_(pred, true):
    """计算平均绝对误差 (Mean Absolute Error)"""
    return np.mean(np.abs(pred - true), axis=(0, 1))


def mse_(pred, true):
    """计算均方误差 (Mean Squared Error)"""
    return np.mean((pred - true) ** 2, axis=(0, 1))


def rmse_(pred, true):
    """计算均方根误差 (Root Mean Squared Error)"""
    return np.sqrt(mse_(pred, true))


def mape_(pred, true):
    """计算平均绝对百分比误差 (Mean Absolute Percentage Error)"""
    true = np.where(true == 0, 1e-10, true)  # 避免除零错误
    return np.mean(np.abs((pred - true) / true), axis=(0, 1))


def mspe_(pred, true):
    """计算均方百分比误差 (Mean Squared Percentage Error)"""
    true = np.where(true == 0, 1e-10, true)  # 避免除零错误
    return np.mean(np.square((pred - true) / true), axis=(0, 1))


def metrics_indivisual(pred, true):
    """批量计算所有评估指标（按最后一维统计）"""
    mae = mae_(pred, true)
    mse = mse_(pred, true)
    rmse = rmse_(pred, true)
    mape = mape_(pred, true)
    mspe = mspe_(pred, true)
    rse = rse_(pred, true)
    corr = correlation_(pred, true)
    
    return mae, mse, rmse, mape, mspe


