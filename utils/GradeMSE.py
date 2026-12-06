import argparse
from pathlib import Path

import numpy as np
import pandas as pd


WIND_BINS = [0.0, 3.4, 5.5, 8.0, 10.8, 13.9, 17.2,
             20.8, 24.5, 28.5, 32.7, 37.0, 41.5, 46.2, 51.0, 56.1, np.inf]
WAVE_BINS = [0, 0.5, 1.25, 2.5, 4.0, 6.0, 9.0, 14.0, np.inf]


def _load_pair(pred_path, true_path):
    preds_raw = np.load(pred_path)
    trues_raw = np.load(true_path)
    if preds_raw.shape != trues_raw.shape:
        raise ValueError(f'pred/true shape mismatch: {preds_raw.shape} vs {trues_raw.shape}')
    return preds_raw, trues_raw


def _level_metrics(t_vals, p_vals, bins, name, label):
    # 完全沿用原 GradeMSE.py 的离散化口径：np.digitize 后在等级空间计算 MSE/MAE/Accuracy。
    t_lvl = np.digitize(t_vals, bins) - 1
    p_lvl = np.digitize(p_vals, bins) - 1

    level_mse = np.mean((t_lvl - p_lvl) ** 2)
    level_mae = np.mean(np.abs(t_lvl - p_lvl))
    level_mape = np.mean(np.abs(t_lvl - p_lvl) / np.maximum(np.abs(t_lvl), 1)) * 100
    acc = np.mean(t_lvl == p_lvl) * 100

    print(f"\n[{label}] [{name}] 离散等级评估 (Level-based Metrics)")
    print('-' * 50)
    print(f'  Level MSE: {level_mse:.4f} (反映级差波动)')
    print(f'  Level MAE: {level_mae:.4f} (平均偏离几个等级)')
    print(f'  Level MAPE: {level_mape:.2f}% (等级相对误差，分母下限为 1)')
    print(f'  Exact Level Accuracy: {acc:.2f}%')
    print('-' * 50)

    return {
        'label': label,
        'element': name,
        'level_mse': float(level_mse),
        'level_mae': float(level_mae),
        'level_mape': float(level_mape),
        'exact_level_accuracy': float(acc),
        'num_points': int(t_vals.size),
    }


def evaluate_level_mse_metrics(pred_path, true_path, u_idx=-1, v_idx=0, wave_idx=3, label='result'):
    preds_raw, trues_raw = _load_pair(pred_path, true_path)

    p_flat = preds_raw.reshape(-1, preds_raw.shape[-1])
    t_flat = trues_raw.reshape(-1, trues_raw.shape[-1])

    p_ws = np.sqrt(p_flat[:, u_idx] ** 2 + p_flat[:, v_idx] ** 2)
    t_ws = np.sqrt(t_flat[:, u_idx] ** 2 + t_flat[:, v_idx] ** 2)
    rows = [_level_metrics(t_ws, p_ws, WIND_BINS, 'Wind Speed (Beaufort Scale)', label)]

    p_wave = p_flat[:, wave_idx]
    t_wave = t_flat[:, wave_idx]
    rows.append(_level_metrics(t_wave, p_wave, WAVE_BINS, 'Wave Height (Sea State)', label))
    return rows


def _paths_from_result_dir(result_dir, pred_path=None, true_path=None):
    if pred_path and true_path:
        return Path(pred_path), Path(true_path)
    result_dir = Path(result_dir)
    return result_dir / 'pred.npy', result_dir / 'true.npy'


def main():
    parser = argparse.ArgumentParser(description='GradeMSE evaluation using the original wind/wave level bins.')
    parser.add_argument('--result_dir', nargs='+', default=['test_results/ETT.sh_PathFormer_ftDalian_3h_no_tide_slM_pl32_24'])
    parser.add_argument('--labels', nargs='*', default=None)
    parser.add_argument('--pred_path', default=None, help='single-run override for pred.npy')
    parser.add_argument('--true_path', default=None, help='single-run override for true.npy')
    parser.add_argument('--u_idx', type=int, default=-1)
    parser.add_argument('--v_idx', type=int, default=0)
    parser.add_argument('--wave_idx', type=int, default=3)
    parser.add_argument('--csv', default=None, help='optional CSV path for comparison table')
    args = parser.parse_args()

    labels = args.labels or [Path(p).name for p in args.result_dir]
    if len(labels) != len(args.result_dir):
        raise ValueError('--labels length must match --result_dir length')

    all_rows = []
    for result_dir, label in zip(args.result_dir, labels):
        pred_path, true_path = _paths_from_result_dir(result_dir, args.pred_path, args.true_path)
        print(f'\n=== GradeMSE source: {label} ===')
        print(f'pred: {pred_path}')
        print(f'true: {true_path}')
        all_rows.extend(evaluate_level_mse_metrics(pred_path, true_path, args.u_idx, args.v_idx, args.wave_idx, label))

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_rows).to_csv(out, index=False)
        print(f'\nSaved GradeMSE table to {out}')


if __name__ == '__main__':
    main()
