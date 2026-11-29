import os
import random

import numpy as np
import pandas as pd
import torch
from merlion.transform.normalize import MeanVarNormalize, MinMaxNormalize
from merlion.utils import TimeSeries
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from utils import subsequences

from .augmentations import DataTransform
from .generate_negative import *


class Load_Dataset(Dataset):
    '''
    Bọc mảng dữ liệu (cửa sổ và nhãn) thành một `Dataset` của Pytorch
    Để DataLoader lấy ra từng mẫu và gom lại thành batch
    Nguyên nhân là vì `DataLoader` của Pytorch không làm việc trực tiếp với mảng NumPy
    Nó cần một đối tượng Dataset trả lời được hai câu hỏi:
    - Có tổng cộng bao nhiêu mẫu? __len__()
    - Mẫu thứ i là gì? __getitem__(i)
    '''

    # Initialize your data, download, etc.
    def __init__(self, dataset, config):
        super(Load_Dataset, self).__init__()

        X_train = dataset["samples"]
        y_train = dataset["labels"]

        if len(X_train.shape) < 3:
            X_train = X_train.unsqueeze(2)

        # if X_train.shape.index(min(X_train.shape)) != 1:  # make sure the Channels in second dim
        #     X_train = X_train.permute(0, 2, 1)

        # Chuyển NumPy sang Tensor
        if isinstance(X_train, np.ndarray):
            self.x_data = torch.from_numpy(X_train)
            self.y_data = torch.from_numpy(y_train).long()
        else:
            self.x_data = X_train
            self.y_data = y_train

        # Lưu số lượng mẫu
        self.len = X_train.shape[0]

        # Tăng cường dữ liệu, nhưng SWaT không có attr này nên không tăng cường dữ liệu
        if hasattr(config, 'augmentation'):
            self.aug1, self.aug2 = DataTransform(self.x_data, config)

    def __getitem__(self, index):
        if hasattr(self, 'aug1'):
            return self.x_data[index], self.y_data[index], self.aug1[index], self.aug2[index]
        else:
            return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.len


# Gives label values (test_y_window) by time window.
def data_generator(train_data, test_data, train_labels, test_labels, seed, configs):
    '''
    Hàm này làm nhiệm vụ:
    1. Chia dữ liệu thành các cửa sổ (window) theo window_size và time_step
    2. Chia tập test thành tập validation (20% của tập test)
    3. Nếu configs.rate > 0, thì tạo ra các mẫu bất thường (anomaly) bằng cách cắt dán (cut and paste) các cửa sổ bất thường vào tập train
    4. Trả về các DataLoader của tập train, validation và test
    '''
    # Mục đích: đếm xem tập test có bao nhiêu đoạn (đợt) bất thường.
    # Với SWaT, đó là số đợt tấn công.
    test_anomaly_window_num = int(len(np.where(test_labels[1:] != test_labels[:-1])[0]) / 2)

    # Tạo các cửa sổ trượt
    train_x = subsequences(train_data, configs.window_size, configs.time_step)
    test_x = subsequences(test_data, configs.window_size, configs.time_step)
    train_y = subsequences(train_labels, configs.window_size, configs.time_step)
    test_y = subsequences(test_labels, configs.window_size, configs.time_step)

    # Vấn đề cần giải quyết: sau khi cắt cửa sổ, nhãn có dạng (N, 32), tức mỗi cửa sổ có 32 nhãn, mỗi điểm một nhãn.
    # Nhưng model phân loại cả cửa sổ thành 0 hoặc 1, nên cần gộp 32 nhãn đó thành 1 nhãn duy nhất.
    train_y_window = np.zeros(train_x.shape[0])
    test_y_window = np.zeros(test_x.shape[0])
    train_anomaly_window_num = 0
    # Gộp 32 nhãn thành 1 nhãn cho mỗi cửa sổ
    for i, item in enumerate(train_y[:]):
        # Nếu trong 16 điểm đầu có ít nhất 1 điểm bất thường thì cả cửa sổ được gán nhãn 1.
        if sum(item[:configs.time_step]) >= 1:
            train_anomaly_window_num += 1
            train_y_window[i] = 1
        else:
            train_y_window[i] = 0

    for i, item in enumerate(test_y[:]):
        if sum(item[:configs.time_step]) >= 1:
            test_y_window[i] = 1
        else:
            test_y_window[i] = 0
    train_y = train_y_window
    test_y = test_y_window
    if configs.dataset == 'UCR' or configs.dataset == 'IOpsCompetition':
        _, val_x, _, val_y = train_test_split(train_x, train_y, test_size=0.2, shuffle=True,
                                                        random_state=seed,
                                                        stratify=test_y_window)
    elif configs.dataset == 'SWaT':
        # SWaT: val giống code gốc, nhưng chấm điểm trên TOÀN BỘ tập test theo đúng thứ tự thời gian
        # (khớp Table 2 của paper: val 5624, test 28118 cửa sổ)
        _, val_x, _, val_y = train_test_split(test_x, test_y_window, test_size=0.2, shuffle=True, random_state=seed,
                                              stratify=test_y_window)
    else:
        test_x, val_x, test_y, val_y = train_test_split(test_x, test_y_window, test_size=0.2, shuffle=True, random_state=seed,
                                          stratify=test_y_window)

    train_origin = train_x.copy()

    if ((configs.rate != 0) and (configs.rate <= 1)):
        train_aug_x = cut_add_paste_outlier(train_origin, configs)
        sample_num = int(configs.rate * len(train_origin))
        sample_list = [i for i in range(sample_num)]
        sample_list = random.sample(sample_list, sample_num)
        sample = train_aug_x[sample_list, :, :]
    elif configs.rate > 1:
        train_aug_x_1 = cut_add_paste_outlier(train_origin, configs)
        train_aug_x_2 = cut_add_paste_outlier(train_origin, configs)
        train_aug_x = np.concatenate((train_aug_x_1, train_aug_x_2), axis=0)
        sample_num = int(configs.rate * len(train_origin))
        sample_list = [i for i in range(sample_num)]
        sample_list = random.sample(sample_list, sample_num)
        sample = train_aug_x[sample_list, :, :]
    else:
        sample_num = 0
        sample = train_x[[], :, :]

    train_aug_x = sample
    train_aug_y = np.zeros(sample_num) + 1

    train_x = np.concatenate((train_x, train_aug_x), axis=0)
    train_y = np.concatenate((train_y, train_aug_y), axis=0)

    train_x = train_x.transpose((0, 2, 1))
    val_x = val_x.transpose((0, 2, 1))
    test_x = test_x.transpose((0, 2, 1))

    train_dat_dict = dict()
    train_dat_dict["samples"] = train_x
    train_dat_dict["labels"] = train_y

    val_dat_dict = dict()
    val_dat_dict["samples"] = val_x
    val_dat_dict["labels"] = val_y

    test_dat_dict = dict()
    test_dat_dict["samples"] = test_x
    test_dat_dict["labels"] = test_y

    train_dataset = Load_Dataset(train_dat_dict, configs)
    val_dataset = Load_Dataset(val_dat_dict, configs)
    test_dataset = Load_Dataset(test_dat_dict, configs)

    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=configs.batch_size,
                                               shuffle=True, drop_last=configs.drop_last,
                                               num_workers=0)
    val_loader = torch.utils.data.DataLoader(dataset=val_dataset, batch_size=configs.batch_size,
                                               shuffle=True, drop_last=False,
                                               num_workers=0)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=configs.batch_size,
                                              shuffle=False, drop_last=False,
                                              num_workers=0)
    return train_loader, val_loader, test_loader, test_anomaly_window_num




