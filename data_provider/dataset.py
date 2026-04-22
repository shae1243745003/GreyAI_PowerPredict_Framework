import torch
from torch.utils.data import Dataset
import numpy as np
from sklearn.preprocessing import MinMaxScaler

class ElectricLoadDataset(Dataset):
    """
    原生开源时间序列数据集类 (待重构升级)
    """
    def __init__(self, data_array, seq_len=5, pred_len=1):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.raw_data = np.array(data_array).reshape(-1, 1)
        
        # 数据归一化
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.scaled_data = self.scaler.fit_transform(self.raw_data)

    def __len__(self):
        return len(self.scaled_data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, index):
        """
        【学生作业核心拦截点】
        此处需要学生注入 GreyModel 类逻辑。
        """
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.scaled_data[s_begin:s_end]
        seq_y = self.scaled_data[r_begin:r_end]

        return torch.FloatTensor(seq_x), torch.FloatTensor(seq_y)
"""
