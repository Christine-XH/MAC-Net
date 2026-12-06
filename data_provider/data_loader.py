import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features
import warnings
import pickle

warnings.filterwarnings('ignore')


def _normalize_data_paths(data_path):
    if isinstance(data_path, str):
        return [data_path]
    if isinstance(data_path, (list, tuple)):
        if not data_path:
            raise ValueError("data_path list cannot be empty")
        if not all(isinstance(path, str) for path in data_path):
            raise TypeError("data_path list must contain strings")
        return list(data_path)
    raise TypeError("data_path must be a string or list of strings")


def _resolve_data_path(root_path, data_path):
    if os.path.isabs(data_path):
        return data_path
    return os.path.join(root_path, data_path)


def _read_csv_frames(root_path, data_path):
    return [pd.read_csv(_resolve_data_path(root_path, path)) for path in _normalize_data_paths(data_path)]


def _get_split_borders(data_len, seq_len, location=False):
      
    num_train = int(data_len * 0.8)
    # num_test = int(data_len * 0.2) if location else 0
    num_test = int(data_len * 0.2) 
    num_vali = data_len - num_train - num_test

    return [
        (0, num_train),
        # (0, int(data_len * 0.6)),
        # (num_train - seq_len, num_train + num_vali),
        (data_len - num_test - seq_len, data_len),
        (data_len - num_test - seq_len, data_len)
    ]
    



def _clip_borders(border1, border2, data_len):
    return max(0, border1), min(data_len, border2)


def _build_time_features(dates, timeenc, freq):
    df_stamp = pd.DataFrame({'date': dates})
    df_stamp['date'] = pd.to_datetime(df_stamp.date)
    if timeenc == 0:
        df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
        df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
        df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
        df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
        return df_stamp.drop(['date'], axis=1).values
    if timeenc == 1:
        data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=freq)
        return data_stamp.transpose(1, 0)
    raise ValueError(f"Unsupported timeenc: {timeenc}")


def _build_index_map(segments, seq_len, pred_len):
    index_map = []
    for seg_idx, segment in enumerate(segments):
        length = len(segment['data_x']) - seq_len - pred_len + 1
        for local_index in range(max(0, length)):
            index_map.append((seg_idx, local_index))
    return index_map


def _load_or_fit_scaler(scale, scaler, scale_path, train_parts):
    if not scale:
        return scaler
    if scale_path:
        if os.path.exists(scale_path):
            with open(scale_path, 'rb') as f:
                return pickle.load(f)
        raise FileNotFoundError(f"未找到 scaler 文件：{scale_path}")
    train_parts = [part for part in train_parts if len(part) > 0]
    if not train_parts:
        raise ValueError("No training data available for scaler fitting")
    scaler.fit(np.concatenate(train_parts, axis=0))
    return scaler


def _prepare_common_frame(df_raw, target):
    cols = list(df_raw.columns)
    cols.remove('date')
    if target not in cols:
        raise ValueError(f"target列'{target}' 不存在于数据中")
    cols.remove(target)
    return df_raw[['date'] + cols + [target]]


def _prepare_location_frame(df_raw, target):
    exclude_cols = ['date', 'lat', 'lon']
    cols = [col for col in df_raw.columns if col not in exclude_cols]
    if target not in cols:
        raise ValueError(f"target列'{target}' 不存在于数据中")
    cols.remove(target)
    return df_raw[['date', 'lat', 'lon'] + cols + [target]]


def _select_data_columns(df_raw, features, target, dataset_kind):
    if dataset_kind == 'location':
        return df_raw[df_raw.columns[3:]]
    if dataset_kind == 'target' and features == 'S':
        return df_raw[[target]]
    return df_raw[df_raw.columns[1:]]


def _build_split_segments(root_path, data_path, set_type, seq_len, pred_len,
                          features, target, scale, scaler, scale_path,
                          timeenc, freq, dataset_kind):
    raw_frames = _read_csv_frames(root_path, data_path)
    prepared = []
    train_parts = []
    is_location = dataset_kind == 'location'

    for df_raw in raw_frames:
        df_raw = _prepare_location_frame(df_raw, target) if is_location else _prepare_common_frame(df_raw, target)
        borders = _get_split_borders(len(df_raw), seq_len, location=is_location)
        train_border1, train_border2 = _clip_borders(*borders[0], len(df_raw))
        df_data = _select_data_columns(df_raw, features, target, dataset_kind)
        train_parts.append(df_data[train_border1:train_border2].values)
        prepared.append((df_raw, df_data, borders))

    scaler = _load_or_fit_scaler(scale, scaler, scale_path, train_parts)

    segments = []
    for df_raw, df_data, borders in prepared:
        border1, border2 = _clip_borders(*borders[set_type], len(df_raw))
        if is_location and set_type == 0:
            for label, (start, _) in zip(['train', 'valid', 'test'], borders):
                start, _ = _clip_borders(start, start, len(df_raw))
                if 0 <= start < len(df_raw):
                    print(f"{label} start time :{df_raw['date'].iloc[start]}")
        elif set_type == 1 and 0 <= border1 < len(df_raw):
            print(f"start date of val: {df_raw['date'].iloc[border1]}")
        elif set_type == 2 and 0 <= border1 < len(df_raw):
            print(f"start date of test: {df_raw['date'].iloc[border1]}")
        elif set_type == 0 and 0 <= border1 < len(df_raw):
            print(f"start date of train: {df_raw['date'].iloc[border1]}")

        data = scaler.transform(df_data.values) if scale else df_data.values
        data_slice = data[border1:border2]
        data_stamp = _build_time_features(df_raw['date'][border1:border2], timeenc, freq)
        segment = {
            'data_x': data_slice,
            'data_y': data_slice,
            'data_stamp': data_stamp,
        }
        if is_location:
            lat = (df_raw['lat'][border1:border2].values) / 90.0
            lon = (df_raw['lon'][border1:border2].values) / 180.0
            segment['location'] = np.stack([lat, lon], axis=1)
        segments.append(segment)

    index_map = _build_index_map(segments, seq_len, pred_len)
    return scaler, segments, index_map


def _concat_segment_value(segments, key):
    values = [segment[key] for segment in segments if len(segment[key]) > 0]
    if not values:
        return np.array([])
    return np.concatenate(values, axis=0)


class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 scale_path=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        assert flag in ['train', 'test', 'val']
        # type_map = {'train': 0, 'val': 1, 'test': 2}
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.scale_path = scale_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        self.scaler, self.segments, self.index_map = _build_split_segments(
            self.root_path, self.data_path, self.set_type, self.seq_len, self.pred_len,
            self.features, self.target, self.scale, self.scaler, self.scale_path,
            self.timeenc, self.freq, dataset_kind='custom'
        )
        self.data_x = _concat_segment_value(self.segments, 'data_x')
        self.data_y = _concat_segment_value(self.segments, 'data_y')
        self.data_stamp = _concat_segment_value(self.segments, 'data_stamp')

    def __getitem__(self, index):
        seg_idx, local_index = self.index_map[index]
        segment = self.segments[seg_idx]
        s_begin = local_index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = segment['data_x'][s_begin:s_end]
        seq_y = segment['data_y'][r_begin:r_end]
        seq_x_mark = segment['data_stamp'][s_begin:s_end]
        seq_y_mark = segment['data_stamp'][r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.index_map)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Pred_New(Dataset):
    def __init__(self, data, scale_path, 
                 flag='pred', size=None, features='S', 
                 target='OT', scale=True, inverse=False, timeenc=0, freq='15min', cols=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['pred_new']

        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.scale_path = scale_path
        self.data = data 
        self.__read_data__()

    def __read_data__(self):
        
        self.scaler = StandardScaler()
        
        # 用 pickle 加载 scaler
        if os.path.exists(self.scale_path):
            with open(self.scale_path, 'rb') as f:
                self.scaler = pickle.load(f)  # 反序列化，恢复 StandardScaler 对象
            f.close()
        else:
            raise FileNotFoundError(f"未找到 scaler 文件：{self.scale_path}")
        
        
        # df_raw = pd.read_csv(os.path.join(self.root_path,
        #                                   self.data_path))
        df_raw = self.data
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        if self.cols:
            cols = self.cols.copy()
            if self.target in cols:
                cols.remove(self.target)
                cols = cols + [self.target]
        else:
            cols = list(df_raw.columns)
            cols.remove('date')
            if self.target in cols:
                cols.remove(self.target)
                cols = cols + [self.target]
            else:
                raise ValueError(f"target列 '{self.target}' 不存在于数据中")
        
        df_raw = df_raw[['date'] + cols]
        border1 = len(df_raw) - self.seq_len
        border2 = len(df_raw)
        
        # 提供的历史数据长度小于需求的历史数据长度
        if border1 < 0:
            print("历史数据长度小于需求历史数据长度，请重新传入数据！")

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            # 与 Dataset_target 一致：单变量 scaler 只拟合 target，传入多列历史时也只对 target 做 transform
            df_data = df_raw[[self.target]]

        if self.scale:
            # self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        tmp_stamp = df_raw[['date']][border1:border2]
        tmp_stamp['date'] = pd.to_datetime(tmp_stamp.date)
        pred_dates = pd.date_range(tmp_stamp.date.values[-1], periods=self.pred_len + 1, freq=self.freq)

        df_stamp = pd.DataFrame(columns=['date'])
        df_stamp.date = list(tmp_stamp.date.values) + list(pred_dates[1:])
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = self.data_x[r_begin:r_begin + self.label_len]
        else:
            seq_y = self.data_y[r_begin:r_begin + self.label_len]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_Location(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 scale_path=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.scale_path = scale_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        self.scaler, self.segments, self.index_map = _build_split_segments(
            self.root_path, self.data_path, self.set_type, self.seq_len, self.pred_len,
            self.features, self.target, self.scale, self.scaler, self.scale_path,
            self.timeenc, self.freq, dataset_kind='location'
        )
        self.data_x = _concat_segment_value(self.segments, 'data_x')
        self.data_y = _concat_segment_value(self.segments, 'data_y')
        self.data_stamp = _concat_segment_value(self.segments, 'data_stamp')
        self.location = _concat_segment_value(self.segments, 'location')

    def __getitem__(self, index):
        seg_idx, local_index = self.index_map[index]
        segment = self.segments[seg_idx]
        s_begin = local_index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = segment['data_x'][s_begin:s_end]
        seq_y = segment['data_y'][r_begin:r_end]
        seq_x_mark = segment['data_stamp'][s_begin:s_end]
        seq_y_mark = segment['data_stamp'][r_begin:r_end]
        location = segment['location'][s_begin:s_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, location

    def __len__(self):
        return len(self.index_map)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Pred_New_location(Dataset):
    def __init__(self, data, scale_path, 
                 flag='pred', size=None, features='S', 
                 target='OT', scale=True, inverse=False, timeenc=0, freq='15min', cols=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['pred_new']

        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.scale_path = scale_path
        self.data = data 
        self.__read_data__()

    def __read_data__(self):
        
        self.scaler = StandardScaler()
        
        # 用 pickle 加载 scaler
        if os.path.exists(self.scale_path):
            with open(self.scale_path, 'rb') as f:
                self.scaler = pickle.load(f)  # 反序列化，恢复 StandardScaler 对象
            f.close()
        else:
            raise FileNotFoundError(f"未找到 scaler 文件：{self.scale_path}")
        
        
        # df_raw = pd.read_csv(os.path.join(self.root_path,
        #                                   self.data_path))
        df_raw = self.data
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        if self.cols:
            cols = self.cols.copy()
            # cols.remove(self.target)
        else:
            cols = list(df_raw.columns)
            exclude_cols = ['date', 'lat', 'lon']
            cols = [col for col in cols if col not in exclude_cols]
            
        # df_raw = df_raw[['date'] + cols + [self.target]]
        
        df_raw = df_raw[['date', 'lat', 'lon'] + cols]
        border1 = len(df_raw) - self.seq_len
        border2 = len(df_raw)
        
        # 提供的历史数据长度小于需求的历史数据长度
        if border1 < 0:
            print("历史数据长度小于需求历史数据长度，请重新传入数据！")

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[3:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            # self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        tmp_stamp = df_raw[['date']][border1:border2]
        tmp_stamp['date'] = pd.to_datetime(tmp_stamp.date)
        pred_dates = pd.date_range(tmp_stamp.date.values[-1], periods=self.pred_len + 1, freq=self.freq)

        df_stamp = pd.DataFrame(columns=['date'])
        df_stamp.date = list(tmp_stamp.date.values) + list(pred_dates[1:])
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp
        
        # lat 维度 lon 经度
        self.lat = (df_raw['lat'][border1:border2].values)/90.0
        self.lon = (df_raw['lon'][border1:border2].values)/180.0
        self.location = np.stack([self.lat, self.lon], axis=1)

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = self.data_x[r_begin:r_begin + self.label_len]
        else:
            seq_y = self.data_y[r_begin:r_begin + self.label_len]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        
        seq_x_locations = self.location[s_begin:s_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_locations

    def __len__(self):
        return len(self.data_x) - self.seq_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
    

class Dataset_target(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 scale_path=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        # type_map = {'train': 0, 'val': 1, 'test': 1}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.scale_path = scale_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        self.scaler, self.segments, self.index_map = _build_split_segments(
            self.root_path, self.data_path, self.set_type, self.seq_len, self.pred_len,
            self.features, self.target, self.scale, self.scaler, self.scale_path,
            self.timeenc, self.freq, dataset_kind='target'
        )
        self.data_x = _concat_segment_value(self.segments, 'data_x')
        self.data_y = _concat_segment_value(self.segments, 'data_y')
        self.data_stamp = _concat_segment_value(self.segments, 'data_stamp')

    def __getitem__(self, index):
        seg_idx, local_index = self.index_map[index]
        segment = self.segments[seg_idx]
        s_begin = local_index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = segment['data_x'][s_begin:s_end]
        seq_y = segment['data_y'][r_begin:r_end]
        seq_x_mark = segment['data_stamp'][s_begin:s_end]
        seq_y_mark = segment['data_stamp'][r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.index_map)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

