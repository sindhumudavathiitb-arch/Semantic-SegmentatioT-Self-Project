"""
Unit tests for U-Net model forward pass and output dimensions.
"""

import torch
import pytest
from src.model import UNet, get_model


def test_unet_output_shape():
    model = get_model(num_classes=5, in_channels=3)
    dummy_input = torch.randn(2, 3, 128, 128)
    output = model(dummy_input)
    assert output.shape == (2, 5, 128, 128)


def test_unet_binary_segmentation():
    model = UNet(in_channels=1, num_classes=1, features=[16, 32, 64])
    dummy_input = torch.randn(1, 1, 64, 64)
    output = model(dummy_input)
    assert output.shape == (1, 1, 64, 64)
