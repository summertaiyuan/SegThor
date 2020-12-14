from torch import nn
import torch
def get_full_model(model_name = 'UNet', loss_name = 'CombinedLoss', n_classes=5, pretrained=True,alpha=1.0):
    if loss_name == 'CombinedLoss':
        from .loss import Dice_Label_smooth
        loss =Dice_Label_smooth(alpha=alpha)
    elif loss_name == 'Boundary_loss':
        from .loss import Boundary_Label_smooth
        loss = Boundary_Label_smooth()
    elif loss_name=='Topk':
        from .loss import DC_topk_loss
        loss = DC_topk_loss({'batch_dice':True, 'smooth':1e-5,'do_bg':False}, {'k':10})
    elif loss_name=='self':
        from .loss import Self_Loss
        loss = Self_Loss()
    elif loss_name=='Regular':
        from .loss import Combined_Loss
        loss = Combined_Loss()

        
    if model_name == 'UNet':
        from .Unet_like import UNet
        net = UNet(in_ch=3, out_ch=5)
    elif model_name == 'DeepLabV3Plus':
        from .deeplab import DeepLabV3Plus
        net = DeepLabV3Plus(
            n_classes=5,
            # n_blocks=[3, 4, 23, 3],
            n_blocks=[2, 2, 2, 3],
            atrous_rates=[6, 12, 18],
            multi_grids=[1, 2, 4],
            output_stride=16,
        )
    elif model_name == 'SE':
        from .refine_model import UNet_se
        net = UNet_se(in_ch=3, out_ch=5)
    elif model_name == 'dilated':
        from .refine_model import UNet_dilated
        net = UNet_dilated(in_ch=3, out_ch=5)
    elif model_name =='RefineNet':
        from .RefineNet import rf101
        net = rf101(5, imagenet=False, pretrained=True)
    elif model_name == 'CENet':
        from .CENet import CE_Net_OCT
        net = CE_Net_OCT(num_classes=5, num_channels=3)
    elif model_name =='AttU_net':
        from .Unet_like import AttU_Net
        net = AttU_Net(img_ch=3, output_ch=5)
    elif model_name == 'ResUNet101':
        from .my_unet import ResUNet101
        net = ResUNet101(n_channels=3, n_classes=n_classes, drop_rate=0., pretrained=pretrained)
    elif model_name == 'ResUNet152':
        from .my_unet import ResUNet152
        net = ResUNet152(n_channels=3, n_classes=n_classes, drop_rate=0., pretrained=pretrained)
    elif model_name == 'DenseUNet121':
        from .my_unet import DenseUNet121
        net = DenseUNet121(n_channels=3, n_classes=n_classes, drop_rate=0., pretrained=pretrained)    
    elif model_name == 'DenseUNet161':
        from .my_unet import DenseUNet161
        net = DenseUNet161(n_channels=3, n_classes=n_classes, drop_rate=0., pretrained=pretrained)
    elif model_name == 'DenseUNet201':
        from .my_unet import DenseUNet201
        net = DenseUNet201(n_channels=3, n_classes=n_classes, drop_rate=0., pretrained=pretrained)
    elif model_name == 'DenseUNet169':
        from .my_unet import DenseUNet169
        net = DenseUNet169(n_channels=3, n_classes=n_classes, drop_rate=0., pretrained=pretrained)

    return net, loss