"""
Evaluation Metrics for Semantic Segmentation: mIoU, Dice Score, and Pixel Accuracy
"""

from typing import Dict, List, Any
import numpy as np
import torch


def calculate_pixel_accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute percentage of correctly classified pixels across the entire batch.
    preds: [B, H, W]
    targets: [B, H, W]
    """
    correct = (preds == targets).sum().item()
    total = targets.numel()
    return float(correct / total) if total > 0 else 0.0


def calculate_iou_per_class(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> List[float]:
    """
    Compute Intersection over Union (IoU) for each individual class.
    """
    ious = []
    preds_flat = preds.view(-1)
    targets_flat = targets.view(-1)

    for c in range(num_classes):
        intersection = ((preds_flat == c) & (targets_flat == c)).sum().item()
        union = ((preds_flat == c) | (targets_flat == c)).sum().item()

        if union == 0:
            ious.append(float("nan"))  # Class not present in ground truth or prediction
        else:
            ious.append(float(intersection / union))

    return ious


def calculate_mean_iou(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    """
    Compute Mean Intersection over Union (mIoU) across present classes.
    """
    ious = calculate_iou_per_class(preds, targets, num_classes)
    valid_ious = [iou for iou in ious if not np.isnan(iou)]
    return float(np.mean(valid_ious)) if valid_ious else 0.0


def calculate_dice_score(preds: torch.Tensor, targets: torch.Tensor, num_classes: int, smooth: float = 1e-6) -> float:
    """
    Compute Mean Dice Similarity Coefficient (F1-score) across classes.
    """
    dices = []
    preds_flat = preds.view(-1)
    targets_flat = targets.view(-1)

    for c in range(num_classes):
        intersection = ((preds_flat == c) & (targets_flat == c)).sum().item()
        total_p = (preds_flat == c).sum().item()
        total_t = (targets_flat == c).sum().item()

        if total_p + total_t == 0:
            continue
        dice = (2.0 * intersection + smooth) / (total_p + total_t + smooth)
        dices.append(float(dice))

    return float(np.mean(dices)) if dices else 0.0
