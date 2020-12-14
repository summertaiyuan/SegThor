import argparse
import datetime
import logging
import os
import shutil
import socket
import sys
import time
import traceback
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.backends import cudnn
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from torchsummary import summary
from torchvision import transforms
from tqdm import tqdm

import transforms as tr
from apex import amp
from model.model_loader import get_full_model
from utils import (BasicDataset, CV_kfold, Dice_metrics, beijing, get_metrics,
                   segmentation_metrics)

from model.Unet_like import UNet
# Beijing_time = (datetime.datetime.now() +
#                 datetime.timedelta(hours=8)).strftime('%b%d_%H-%M-%S')

Beijing_time = datetime.datetime.now().strftime('%b%d_%H-%M-%S')
host = socket.gethostname()

data_path = '../data/data_320'
dir_checkpoint = f'../refine_checkpoints/{Beijing_time}_{host}/'
tensorboard_dir = f'../refine_runs/{Beijing_time}_{host}/'
nclass = 5

random.seed(230)
torch.manual_seed(230)
np.random.seed(230)
torch.cuda.manual_seed(230)
cudnn.benchmark = True

def train_net(net,
              loss,
              device,
              epochs=200,
              batch_size=16,
              _lr=0.01,
              save_cp=True,
              writer='None'):



    teacher_path = '/home/gaoteng/SegThor/refine_checkpoints/Dec03_19-49-02_pathfinder/model.pth'
    teacher_net = UNet(in_ch=3, out_ch=5).to(device=device)
    teacher_net.load_state_dict(torch.load(teacher_path)['net']) 
    teacher_net.eval()
    
    if save_cp:
        os.makedirs(dir_checkpoint)
    train_files, test_files = CV_kfold(40, args.CV_flag)
    # preprocess
    train_transforms = transforms.Compose([
        tr.Affine_transform(),
        tr.Normalize(),
        tr.ToTensor2(nclass)])

    test_transforms = transforms.Compose([
        tr.Normalize(),
        tr.ToTensor2(nclass)])

    train_dataset = BasicDataset(
        path=data_path, file_list=train_files, transform=train_transforms)
    test_dataset = BasicDataset(
        path=data_path, file_list=test_files, transform=test_transforms)

    n_train = len(train_dataset)
    n_val = len(test_dataset)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True,drop_last=True)
    val_loader = DataLoader(test_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    optimizer = optim.SGD(net.parameters(), lr=_lr,
                          momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=30, verbose=False, min_lr=1e-5)


    start_epoch = -1
    net.to(device=device)
    criterion = loss.to(device=device)

    if args.if_mixed:
        net, optimizer = amp.initialize(net, optimizer, opt_level="O1") 

    if args.load:
        checkpoint = torch.load(args.load)  # 加载断点
        net.load_state_dict(checkpoint['net'])  # 加载模型可学习参数
        optimizer.load_state_dict(checkpoint['optimizer'])  # 加载优化器参数
        start_epoch = checkpoint['epoch']  # 设置开始的epoch
        scheduler.load_state_dict(checkpoint['lr_schedule'])  # 加载lr_scheduler
        logging.info(f'Model loaded from {args.load}')

    logging.info(f'''Starting training: 
    Epochs:          {epochs}
    Batch size:      {batch_size}
    Learning rate:   {_lr}
    Training size:   {n_train}
    Validation size: {n_val}
    Patience:        {scheduler.patience}
    Checkpoints:     {save_cp}
    Device:          {device.type}
    K_fold:          {args.CV_flag}
        ''')

        
    best_val, flag = 0, 0
    global_step = 0
    # 查看权重初始化方式
    writer.add_histogram('Weight', next(net.named_parameters())[1], 0)
    for epoch in range(start_epoch+1, epochs):
        net.train()
        train_loss = []
        DC_loss = []
        CE_loss = []
        with tqdm(total=n_train, desc=f'Epoch {epoch + 1}/{epochs}', unit='img') as pbar:
            C_lr = optimizer.param_groups[0]['lr']
            for batch in train_loader:
                imgs = batch['image']
                true_masks = batch['label']
                imgs = imgs.to(device=device, dtype=torch.float32)
                true_masks = true_masks.to(device=device, dtype=torch.float32)
                masks_pred = net(imgs)
                with torch.no_grad():
                    teacher_masks = teacher_net(imgs)
                DC,CE = criterion(masks_pred, true_masks,teacher_masks)
                loss = DC+CE
                train_loss.append(loss.item())
                DC_loss.append(DC.item())
                CE_loss.append(CE.item())
                writer.add_scalar('Loss/Batch', loss.item(), global_step)
                pbar.set_postfix(**{'loss (batch)': loss.item()})
                optimizer.zero_grad()
                if args.if_mixed:
                    with amp.scale_loss(loss, optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    loss.backward()
                optimizer.step()
                pbar.update(imgs.shape[0])
                global_step += 1
        writer.add_scalar('Loss/train_dice', np.mean(DC_loss), epoch)
        writer.add_scalar('Loss/train_ce', np.mean(CE_loss), epoch)
        writer.add_scalar('Loss/train', np.mean(train_loss), epoch)
        writer.add_scalar("learning_rate", C_lr, epoch)
        # writer.add_histogram('Grad',next(net.named_parameters())[1].grad,epoch)
        # writer.add_histogram('Weight',next(net.named_parameters())[1],epoch+1)
        val_loss,dice_val_loss,ce_val_loss,dices= eval_net(net, criterion, val_loader, device, n_val,teacher_net)
        if epoch>70:
            scheduler.step(val_loss)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Loss/val_dice', dice_val_loss, epoch)
        writer.add_scalar('Loss/val_ce', ce_val_loss, epoch)
        writer.add_scalar("Dice/Eusophagus", dices[0], epoch)
        writer.add_scalar("Dice/Heart", dices[1], epoch)
        writer.add_scalar("Dice/Trachea", dices[2], epoch)
        writer.add_scalar("Dice/Aorta", dices[3], epoch)
        writer.add_scalar("Dice/Average", np.mean(dices), epoch)
        if np.mean(dices) > best_val:
            best_val = np.mean(dices)
            if save_cp:
                checkpoint = {
                    "net": net.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    "epoch": epoch,
                    'lr_schedule': scheduler.state_dict()
                }
                torch.save(checkpoint, dir_checkpoint +'model.pth')
        writer.add_scalar("Dice/Best_Ave", best_val, epoch)
    logging.info('Complete the training')
    writer.close()

def eval_net(net, criterion, loader, device, n_val,teacher_net):
    net.eval()
    cur_target = []
    cur_predict = []
    eval_loss = []
    DC_loss = []
    CE_loss = []
    with torch.no_grad():
        with tqdm(total=n_val, desc='Validation round', unit='img', leave=False) as pbar:
            for batch in loader:
                imgs = batch['image']
                true_masks = batch['label']
                imgs = imgs.to(device=device, dtype=torch.float32)
                true_masks = true_masks.to(device=device, dtype=torch.float32)
                masks_pred = net(imgs)
                with torch.no_grad():
                    teacher_masks = teacher_net(imgs)
                DC,CE = criterion(masks_pred, true_masks,teacher_masks)
                loss = DC+CE
                eval_loss.append(loss.item())
                DC_loss.append(DC.item())
                CE_loss.append(CE.item())
                cur_target.append(torch.argmax(true_masks, 1).half())
                cur_predict.append(torch.argmax(masks_pred, 1).half())
                pbar.update(imgs.shape[0])
        cur_predict, cur_target = torch.cat(cur_predict, 0), torch.cat(cur_target, 0)
        TPR, dices, Precision, FPR = segmentation_metrics(cur_predict,cur_target,class_idxs=[1,2,3,4])
    return np.mean(eval_loss),np.mean(DC_loss),np.mean(CE_loss),torch.tensor(dices).numpy()


def get_args():
    parser = argparse.ArgumentParser(description='Train the UNet on images and target masks',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-e', '--epochs', metavar='E', type=int, default=500,
                        help='Number of epochs', dest='epochs')
    parser.add_argument('-b', '--batch-size', metavar='B', type=int, nargs='?', default=4,
                        help='Batch size', dest='batchsize')
    parser.add_argument('-l', '--learning-rate', metavar='LR', type=float, nargs='?', default=1e-2,
                        help='Learning rate', dest='lr')
    parser.add_argument('-f', '--load', dest='load', type=str, default=False,
                        help='Load model from a .pth file')
    parser.add_argument('-k', '--k-flod', dest='CV_flag', type=int, default=1,
                        help='Cross verify fold number')
    parser.add_argument('-n', '--GPU_No', dest='gpu', type=int, default=6,
                        help='Specify the GPU machine number')
    parser.add_argument('--model_name', dest='model',type=str,default='UNet')
    parser.add_argument('--loss_name', dest='loss',type=str,default='CombinedLoss')      
    parser.add_argument('--alpha', dest='alpha',type=float,default=1.0)
    parser.add_argument('-m','--Mixed_Precision',action='store_true',dest='if_mixed')    
    return parser.parse_args()


if __name__ == '__main__':
    # torch.set_num_threads(128)
    # logging.Formatter.converter = beijing
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s,%(lineno)d: %(message)s\n',
        datefmt='%Y-%m-%d(%a)%H:%M:%S',
        filename='New_refine.txt',
        filemode='a')
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger().addHandler(console)
    args = get_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net,loss = get_full_model(model_name=args.model,loss_name=args.loss,alpha=args.alpha)
    logging.info(f'''==========================================================================================
        Training start time:{Beijing_time}
        Host:{host}
        tensorboard:{tensorboard_dir}
        checkpoint:{tensorboard_dir}
        Net:{type(net).__name__}
        loss:{args.loss}
        alpha:{args.alpha}
        data:{data_path.split('/')[-1]}
        Mixed_Precision:{args.if_mixed}
        Note:
    ''')
    # summary(net, (1, 304, 304))
    writer = SummaryWriter(log_dir=tensorboard_dir)
    try:
        train_net(net=net,
                  loss=loss,
                  epochs=args.epochs,
                  batch_size=args.batchsize,
                  _lr=args.lr,
                  device=device,
                  writer=writer)
    except KeyboardInterrupt:
        # torch.save(net.state_dict(), 'INTERRUPTED.pth')
        logging.info('Saved interrupt')
        writer.close()
        # shutil.rmtree(tensorboard_dir)
        try:
            sys.exit(0)
        except SystemExit:
            os._exit(0)
    except RuntimeError as e:
        traceback.print_exc()
        # print(type(e))
        writer.close()
        shutil.rmtree(tensorboard_dir)
        