"""
Loss Functions for Semantic Segmentation: CrossEntropy, Dice Loss, and Combined Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Multi-class Soft Dice Loss for segmentation.
    Handles class imbalance by maximizing intersection over union overlap.
    """

    def __init__(self, smooth: float = 1.0, ignore_index: int = -100):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: [B, C, H, W] - Unnormalized network outputs
        targets: [B, H, W] - Ground truth integer labels
        """
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        # One-hot encode targets: [B, C, H, W]
        targets_one_hot = F.one_hot(targets.clamp(min=0), num_classes=num_classes).permute(0, 3, 1, 2).float()

        dice_per_class = []
        for c in range(num_classes):
            p = probs[:, c, :, :].contiguous().view(-1)
            t = targets_one_hot[:, c, :, :].contiguous().view(-1)

            intersection = (p * t).sum()
            union = p.sum() + t.sum()

            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_per_class.append(dice)

        dice_loss = 1.0 - torch.stack(dice_per_class).mean()
        return dice_loss


class CombinedLoss(nn.Module):
    """
    Combined Cross-Entropy + Dice Loss for balanced pixel-level and region-level optimization.
    """

    def __init__(self, ce_weight: float = 0.5, dice_weight: float = 0.5):
        super(CombinedLoss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_loss = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = self.ce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)
        return (self.ce_weight * ce) + (self.dice_weight * dice)
