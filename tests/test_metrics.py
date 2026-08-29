"""
Unit tests for segmentation evaluation metrics.
"""

import torch
import pytest
from src.metrics import calculate_pixel_accuracy, calculate_mean_iou, calculate_dice_score


def test_perfect_metrics():
    preds = torch.tensor([[0, 1], [2, 3]])
    targets = torch.tensor([[0, 1], [2, 3]])

    acc = calculate_pixel_accuracy(preds, targets)
    miou = calculate_mean_iou(preds, targets, num_classes=4)
    dice = calculate_dice_score(preds, targets, num_classes=4)

    assert acc == 1.0
    assert miou == 1.0
    assert dice == 1.0


def test_zero_overlap_metrics():
    preds = torch.zeros((4, 4), dtype=torch.long)
    targets = torch.ones((4, 4), dtype=torch.long)

    acc = calculate_pixel_accuracy(preds, targets)
    assert acc == 0.0
