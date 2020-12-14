import datetime
import glob
import os

import numpy as np
import SimpleITK as sitk
import torch
from sklearn.model_selection import KFold
from torch.utils.data import Dataset


class BasicDataset(Dataset):
    def __init__(self, path=None, file_list=None, transform=None):
        dirs = np.array(sorted(os.listdir(path)))
        self.data_files = []
        self.labels_files = []
        file_list = file_list
        for file in dirs[file_list]:
            # for file in dirs:
            cur_file_dir = os.path.join(path, file)
            for cur_image in os.listdir(cur_file_dir):
                if 'image' in cur_image:
                    self.data_files.append(
                        os.path.join(cur_file_dir, cur_image))
                    self.labels_files.append(os.path.join(
                        cur_file_dir, cur_image.split('image')[0]+'label.npy'))
        self.transform = transform

    def __len__(self):
        return len(self.data_files)

    def __str__(self):
        pass

    def __getitem__(self, index):
        _img = np.load(self.data_files[index])
        _mask = np.load(self.labels_files[index])
        sample = {'image': _img, 'label': _mask}
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


def get_metrics(segmentation, mask, n_class=4):
    results = np.zeros((n_class, 5))
    print(segmentation.shape, mask.shape)
    overlap_measures_filter = sitk.LabelOverlapMeasuresImageFilter()
    hausdorff_distance_filter = sitk.HausdorffDistanceImageFilter()
    for i in range(n_class):
        cur_mask = (mask == i+1).astype(np.int16)
        cur_segmentation = (segmentation == i+1).astype(np.int16)
        segmentation_itk = sitk.GetImageFromArray(cur_segmentation)
        mask_itk = sitk.GetImageFromArray(cur_mask)
        overlap_measures_filter.Execute(segmentation_itk, mask_itk)
        hausdorff_distance_filter.Execute(segmentation_itk, mask_itk)
        results[i, 0] = overlap_measures_filter.GetJaccardCoefficient()
        results[i, 1] = overlap_measures_filter.GetDiceCoefficient()
        results[i, 2] = hausdorff_distance_filter.GetHausdorffDistance()
        results[i, 3] = overlap_measures_filter.GetFalseNegativeError()
        results[i, 4] = overlap_measures_filter.GetFalsePositiveError()
    return results


def segmentation_metrics(outputs, labels, class_idxs=[1, 2, 3, 4]):

    # 真正率 正样本预测结果数/ 正样本实际数
    # 假正率  被预测为正的负样本结果数 /负样本实际数
    # precison  P = TP/(TP+FP)

    TPR, dices, Precision, FPR = [], [], [], []
    for class_idx in class_idxs:
        mask_o = (outputs == class_idx)
        mask_y = (labels == class_idx)
        union = (mask_o * mask_y).sum().float()
        inter = mask_o.sum() + mask_y.sum()
        # v_y = mask_y.sum()
        # v_o = mask_o.sum()
        # v_a = np.prod(labels.shape)

        # if v_y == 0:
        #     TPR.append(0)
        # else:
        #     TPR.append(round(float(union) / v_y, 5))
        if inter == 0:
            dices.append(0)
        else:
            # dices.append(round(float(2 * union) / inter, 5))
            dices.append((2 * union) / inter)
        # if v_o == 0:
        #     Precision.append(0)
        # else:
        #     Precision.append(round(float(union) / v_o, 5))
        # if (v_a - v_y) == 0:
        #     FPR.append(0)
        # else:
        #     FPR.append(round(float(v_o - union) / (v_a - v_y), 5))
    return TPR, dices, Precision, FPR


def Dice_metrics(outputs, labels, class_idxs=[1, 2, 3, 4]):

    # 真正率 正样本预测结果数/ 正样本实际数
    # 假正率  被预测为正的负样本结果数 /负样本实际数
    # precison  P = TP/(TP+FP)

    TPR, dices, Precision, FPR = [], [], [], []
    slice_num = labels.size()[0]
    epsilon = 1e-8
    for class_idx in class_idxs:
        Slice = []
        for num in range(slice_num):
            mask_o = (outputs[num] == class_idx)
            mask_y = (labels[num] == class_idx)
            union = (mask_o * mask_y).sum().float()
            inter = mask_o.sum() + mask_y.sum()
            Slice.append((2 * union+epsilon) / (inter+epsilon))
        dices.append(torch.mean(torch.tensor(Slice)))
    return TPR, dices, Precision, FPR


# logging 日志 转化为北京时间
def beijing(sec, what):
    beijing_time = datetime.datetime.now() + datetime.timedelta(hours=8)
    return beijing_time.timetuple()


def CV_kfold(data_len, flag):
    kf = KFold(n_splits=4, shuffle=True, random_state=42).split(
        list(range(data_len)))
    for _ in range(flag):
        train, test = next(kf)
    return train, test
