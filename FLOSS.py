import torch
import torch.nn as nn
import torch
import torch.nn as nn
import torch.nn.functional as F

class WeightedFocalLoss ( nn.Module ):
    def __init__(self , alpha=None , gamma=2 , reduction='mean'):
        super ( WeightedFocalLoss , self ).__init__ ()
        self.alpha = alpha  # 可以是每个类别的权重张量
        self.gamma = gamma
        self.reduction = reduction

    def forward(self , inputs , targets):
        # 计算交叉熵损失
        ce_loss = F.cross_entropy ( inputs , targets , reduction='none' , weight=self.alpha )

        # 获取预测概率
        p_t = torch.exp ( -ce_loss )

        # 计算Focal Loss
        focal_loss = (1 - p_t) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean ()
        elif self.reduction == 'sum':
            return focal_loss.sum ()
        else:
            return focal_loss


import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss ( nn.Module ):
    def __init__(self , alpha=1 , gamma=2 , reduction='mean'):
        super ( FocalLoss , self ).__init__ ()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self , inputs , targets):
        # 计算交叉熵损失
        ce_loss = F.cross_entropy ( inputs , targets , reduction='none' )

        # 获取预测概率
        p_t = torch.exp ( -ce_loss )

        # 计算Focal Loss
        focal_loss = self.alpha * (1 - p_t) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean ()
        elif self.reduction == 'sum':
            return focal_loss.sum ()
        else:
            return focal_loss
