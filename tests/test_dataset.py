"""
Unit tests for Dataset loaders and synthetic scene generation.
"""

import torch
import pytest
from src.dataset import SyntheticSegmentationDataset


def test_synthetic_dataset_shapes():
    dataset = SyntheticSegmentationDataset(num_samples=5, img_size=(64, 64))
    assert len(dataset) == 5

    image, mask = dataset[0]
    assert image.shape == (3, 64, 64)
    assert mask.shape == (64, 64)
    assert mask.dtype == torch.int64
    assert mask.max().item() <= 4
