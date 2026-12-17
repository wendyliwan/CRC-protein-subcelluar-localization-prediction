# -*- coding: utf-8 -*-
"""Original single-label losses plus a *correct* multi-label focal loss."""
import torch
from torch import nn
from torch.nn import functional as F

class WeightedFocalLoss(nn.Module):
    """Original code-compatible single-label focal loss (integer class targets)."""
    def __init__(self, alpha=None, gamma=2, reduction="mean"):
        super().__init__()
        self.register_buffer("alpha", alpha if isinstance(alpha, torch.Tensor) else None)
        self.gamma = gamma
        self.reduction = reduction
    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, reduction="none", weight=self.alpha)
        pt = torch.exp(-ce)
        losses = (1 - pt).pow(self.gamma) * ce
        if self.reduction == "mean":
            return losses.mean()
        if self.reduction == "sum":
            return losses.sum()
        return losses

class FocalLoss(nn.Module):
    """Original code-compatible single-label focal loss."""
    def __init__(self, alpha=1, gamma=2, reduction="mean"):
        super().__init__()
        self.alpha, self.gamma, self.reduction = alpha, gamma, reduction
    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, reduction="none")
        losses = self.alpha * (1 - torch.exp(-ce)).pow(self.gamma) * ce
        if self.reduction == "mean":
            return losses.mean()
        if self.reduction == "sum":
            return losses.sum()
        return losses

class MultiLabelFocalLoss(nn.Module):
    """Independent sigmoid/focal loss for 7 *multi-hot* labels."""
    def __init__(self, gamma=2.0, pos_weight=None, reduction="mean"):
        super().__init__()
        self.gamma, self.reduction = gamma, reduction
        self.register_buffer("pos_weight", pos_weight)
    def forward(self, logits, targets):
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.pos_weight)
        pt = torch.exp(-F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"))
        loss = ((1 - pt) ** self.gamma) * bce
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        return loss.mean()
