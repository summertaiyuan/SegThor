import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor, einsum


class SoftDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, probs, labels):
        numerator = 2 * torch.sum(labels * probs, 2)
        denominator = torch.sum(labels+probs**2, 2)+self.smooth
        return 1 - torch.mean(numerator / denominator)


def Cross_entrop(probs, labels):
    result = -labels * torch.log(probs+1e-8)
    loss = torch.mean(torch.sum(result, dim=1))
    return loss


class Label_smooth(nn.Module):
    def __init__(self):
        super(Label_smooth, self).__init__()
        self.epsilon = 0.1

    def forward(self, probs, labels):
        result = -((1-self.epsilon)*labels+self.epsilon *
                   (1.0/5)) * torch.log(probs+1e-8)
        return torch.mean(torch.sum(result, dim=1))


def loss_kd_self(probs, labels, teacher_outputs):
    """
    loss function for self training: Tf-KD_{self}
    """
    alpha = 0.1
    T = 20
    loss_CE = Cross_entrop(F.softmax(probs,1),labels)
    D_KL = nn.KLDivLoss()(F.log_softmax(probs/T, dim=1), F.softmax(teacher_outputs/T, dim=1)) * (T * T)  # multiple is 1.0 in most of cases, some cases are 10 or 50
    KD_loss =  (1. - alpha)*loss_CE + alpha*D_KL

    return KD_loss


class Label_smoothing_V2(nn.Module):
    def __init__(self):
        super().__init__()
        self.epsilon = 0.1

    def forward(self, probs, labels):
        N_class =labels.size(1)
        smoothed_labels = torch.zeros_like(labels,requires_grad=False)+self.epsilon/(N_class-1)
        smoothed_labels[labels==1]=1-self.epsilon
        result = - smoothed_labels*torch.log(probs+1e-8)
        return torch.mean(torch.sum(result, dim=1))

class loss_kd_regularization(nn.Module):
    """
    loss function for mannually-designed regularization: Tf-KD_{reg}
    """
    def __init__(self):
        super().__init__()
        self.epsilon = 0.1
        self.T = 20
        self.correct_prob = 0.99 
    def forward(self, probs, labels):
        loss_CE = Cross_entrop(F.softmax(probs,1), labels)
        K = probs.size(1)
        teacher_soft = torch.ones_like(labels)
        teacher_soft = teacher_soft*(1-self.correct_prob)/(K-1)  # p^d(k)
        teacher_soft[labels==1] = self.correct_prob
        loss_soft_regu = Cross_entrop(F.softmax(probs/self.T, dim=1),F.softmax(teacher_soft/self.T, dim=1))*self.T
        KD_loss = (1. - self.epsilon)*loss_CE + self.epsilon*loss_soft_regu
        return KD_loss

class Combined_Loss(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.dice_fun = SoftDiceLoss()
        self.entropy_fun = loss_kd_regularization()

    def forward(self, probs, labels):
        batch_size, n_class = probs.size(0), probs.size(1)
        labels = labels.view(batch_size, n_class, -1)
        probs = probs.view(batch_size, n_class, -1)
        dice_loss = self.dice_fun(F.softmax(probs,1), labels)
        entropy_loss = self.entropy_fun(probs, labels)
        return dice_loss, entropy_loss


class Self_Loss(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.dice_fun = SoftDiceLoss()

    def forward(self, probs, labels,teacher_outputs):
        batch_size, n_class = probs.size(0), probs.size(1)
        labels = labels.view(batch_size, n_class, -1)
        probs = probs.view(batch_size, n_class, -1)
        teacher_outputs = teacher_outputs.view(batch_size, n_class, -1)
        dice_loss = self.dice_fun(F.softmax(probs,1), labels)
        entropy_loss = loss_kd_self(probs,labels,teacher_outputs)
        return dice_loss, entropy_loss


class Dice_Label_smooth(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.s_loss_fun = SoftDiceLoss()
        self.Cross_entrop = Cross_entrop()
        self.Label_smooth = Label_smooth()
        self.alpha = alpha

    def forward(self, probs, labels):
        probs = F.softmax(probs, dim=1)
        batch_size, n_class = probs.size(0), probs.size(1)
        labels = labels.view(batch_size, n_class, -1)
        probs = probs.view(batch_size, n_class, -1)
        # s_loss = self.s_loss_fun(probs, labels) + self.Cross_entrop(probs,labels)
        # s_loss = self.alpha * \
        #     self.s_loss_fun(probs, labels)+self.Label_smooth(probs, labels)
        dice = self.alpha *self.s_loss_fun(probs, labels)
        cross_entrop = self.Label_smooth(probs, labels)
        return dice, cross_entrop


class Binary_dice(nn.Module):
    def __init__(self):
        super(Binary_dice, self).__init__()
        self.s_loss_fun = SoftDiceLoss()
        self.Binary_crossentropy_loss = Cross_entrop()


    def forward(self, probs, labels):
        probs = F.sigmoid(probs)
        batch_size, n_class = probs.size(0), probs.size(1)
        labels = labels.view(batch_size, n_class, -1).float()
        probs = probs.view(batch_size, n_class, -1)
        s_loss = self.s_loss_fun(probs, labels)
        return s_loss


class Boundary_smooth(nn.Module):
    def __init__(self):
        super().__init__()
        self.epsilon = 0.1

    def forward(self, probs, labels, contours):
        result = (-(1-self.epsilon)*labels*torch.log(probs+1e-8) -
                  self.epsilon*(1.0/5)*torch.log(probs+1e-8))*contours
        return torch.mean(torch.sum(result, dim=1))


class Boundary_Label_smooth(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.SoftDice = SoftDiceLoss()
        self.bounds = Boundary_smooth()
        self.alpha = alpha

    def forward(self, probs, labels, contours):
        probs = F.softmax(probs, dim=1)
        batch_size, n_class = probs.size(0), probs.size(1)
        labels = labels.view(batch_size, n_class, -1)
        probs = probs.view(batch_size, n_class, -1)
        contours = contours.view(batch_size, n_class, -1)
        s_loss = self.alpha * \
            self.SoftDice(probs, labels)+self.bounds(probs, labels, contours)
        return s_loss

"""
Boundary loss for highly unbalanced segmentation
https://arxiv.org/abs/1812.07032
"""


class Boundary_Loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = 1.
        self.SoftDice = SoftDiceLoss()

    def forward(self, probs, labels, contours, alpha=1):
        self.alpha = alpha
        probs = F.softmax(probs, dim=1)
        batch_size, n_class = probs.size(0), probs.size(1)
        labels = labels.view(batch_size, n_class, -1)
        probs = probs.view(batch_size, n_class, -1)
        contours = contours.view(batch_size, n_class, -1)
        s_loss = self.alpha * \
            self.SoftDice(probs, labels)+(1-self.alpha) * \
            torch.mean(probs*contours)
        return s_loss

