import torch
import math
import numbers
import random
import numpy as np
import pdb
import SimpleITK as sitk
import imgaug as ia
import imgaug.augmenters as iaa
from imgaug.augmentables.segmaps import SegmentationMapsOnImage
from scipy.ndimage import distance_transform_edt as distance

class Normalize(object):
    """Normalize a tensor image with mean and standard deviation.
    Args:
        mean (tuple): means for each channel.
        std (tuple): standard deviations for each channel.
    """

    def __init__(self):
        pass

    def __call__(self, sample):
        img = sample['image'].astype(np.float32)
        mask = sample['label'].astype(np.float32)
        self.mean = np.mean(img)
        self.std = np.std(img)
        img /= 255.0
        # img -= self.mean
        # img /= self.std
        return {'image': img, 'label': mask}


def to_one_hot(mask, n_class):
    """
    Transform a mask to one hot
    Args:
        mask:
        n_class: number of class for segmentation
    Returns:
        y_one_hot: one hot mask
    """
    y_one_hot = torch.zeros((n_class, mask.shape[1], mask.shape[2]))
    # torch.Tensor scatter_(dim, index, src) 上面已经全部零初始化了
    y_one_hot = y_one_hot.scatter(0, mask, 1).long()
    return y_one_hot


class ToTensor2(object):
    def __init__(self, n_class):
        self.n_class = n_class

    """
    Convert ndarrays in sample to Tensors.
    ########################## worth noting ##################################
    Because the multi-label classification using 4 bce loss function while
    the segmentation using 5 one-hot coding, so for multi-label classification,
    n_class = 4, while for segmentation, n_class = 5
    ########################## worth noting ##################################
    Args:
        n_class:
        sample:
    Returns:
        a dict
        label_s: the one hot mask
    """

    def __call__(self, sample):
        img = np.array(sample['image']).astype(np.float32)
        if img.ndim ==2:
            img = np.expand_dims(img, 0)
        mask = np.expand_dims(np.array(sample['label']).astype(np.float32), 0)
        img = torch.from_numpy(img).float()
        mask = torch.from_numpy(np.round(mask)).long()
        mask = to_one_hot(mask, self.n_class).int()
        return {'image': img, 'label': mask}


class produceRandomlyDeformedImage(object):
    def __init__(self, numcontrolpoints=2, stdDef=30):
        self.numcontrolpoints = numcontrolpoints
        self.stdDef = stdDef

    def __call__(self, sample):
        self.stdDef  = np.random.randint(30)
        img = sample['image']
        mask = sample['label']
        sitkImage = sitk.GetImageFromArray(img, isVector=False)
        sitklabel = sitk.GetImageFromArray(mask, isVector=False)

        transfromDomainMeshSize = [self.numcontrolpoints]*sitkImage.GetDimension()

        tx = sitk.BSplineTransformInitializer(
            sitkImage, transfromDomainMeshSize)

        params = tx.GetParameters()

        paramsNp = np.asarray(params, dtype=float)
        paramsNp = paramsNp + np.random.randn(paramsNp.shape[0])*self.stdDef

        # remove z deformations! The resolution in z is too bad
        paramsNp[0:int(len(params)/3)] = 0

        params = tuple(paramsNp)
        tx.SetParameters(params)

        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(sitkImage)
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetDefaultPixelValue(0)
        resampler.SetTransform(tx)

        resampler.SetDefaultPixelValue(0)
        outimgsitk = resampler.Execute(sitkImage)
        outlabsitk = resampler.Execute(sitklabel)

        outimg = sitk.GetArrayFromImage(outimgsitk)
        outimg = outimg.astype(dtype=np.float32)

        outlbl = sitk.GetArrayFromImage(outlabsitk)
        # outlbl = (outlbl > 0.5).astype(dtype=np.float32)
        return {'image': outimg, 'label': outlbl}



class Affine_transform(object):
    """
    Random rotate the image and label
    Args:
        degree: the rotate degree from (-degree , degree)
    Returns:
        rotated image and mask
    """

    def __init__(self):
        pass
    def __call__(self, sample):
        img = sample['image'].astype(np.uint8)
        mask = sample['label'].astype(np.int32)
        seq = iaa.Sequential([
            # iaa.Dropout([0, 0.05]),      # drop 5% or 20% of all pixels
        #     iaa.Sharpen((0.0, 1.0)),       # sharpen the image
            # iaa.Resize({"height": 320,"width": 320}),
            iaa.Fliplr(0.2),
            iaa.Affine(scale=(0.9, 1.1), translate_percent=(0, 0.1), rotate=(-10, 10),cval=0, mode='constant'),
            iaa.ElasticTransformation(alpha=15, sigma=5)  # apply water effect (affects segmaps)
        ], random_order=True)
        segmap = SegmentationMapsOnImage(mask, shape=img[0].shape)
        seq_det = seq.to_deterministic() #确定一个数据增强的序列
        # img = seq_det.augment_images(img)  # 不能用images,每一张执行的变换都不一致
        for i in range(img.shape[0]):
            img[i] = seq_det.augment_image(img[i]) #将方法应用在原图像上
        mask = seq_det.augment_segmentation_maps([segmap])[0].get_arr().astype(np.uint8)
        return {'image': img, 'label': mask}


class Distance_Map(object):
    def __init__(self):
        pass
    def __call__(self,sample):

        img = sample['image']
        mask = sample['label'].numpy()
        res = np.zeros_like(mask).astype(np.float32)
        C = len(mask)
        for c in range(C):
            posmask = mask[c].astype(np.bool)
            if posmask.any():
                negmask = ~posmask
                res[c] =  distance(negmask) * negmask+(distance(posmask) - 1) * posmask
                res[c] = 1-res[c]/np.amax(res[c])
        res = torch.from_numpy(res)
        mask = torch.from_numpy(mask)
        return {'image': img, 'label': mask ,'contour': res }
        

class Crop(object):
    def __init__(self):
        pass

    def __call__(self, sample):
        img = sample['image']
        mask = sample['label']
        n = img.shape[-1]
        Fixed_size = 224
        start_x = np.random.randint(n-Fixed_size)
        start_y = np.random.randint(n-Fixed_size)
        img = img[:,start_x:(start_x+Fixed_size),start_y:(start_y+Fixed_size)]
        mask = mask[start_x:(start_x+Fixed_size),start_y:(start_y+Fixed_size)]
        return {'image': img, 'label': mask}
        
