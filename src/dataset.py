"""
Dataset & Augmentation Module for Semantic Segmentation
"""

import os
from typing import Tuple, List, Optional, Callable
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF


class SegmentationDataset(Dataset):
    """
    Standard PyTorch Dataset for paired Image and Semantic Mask data.
    """

    def __init__(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        img_size: Tuple[int, int] = (256, 256),
        transform: bool = False
    ):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.img_size = img_size
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Load Image (RGB)
        image = Image.open(self.image_paths[idx]).convert("RGB")
        image = image.resize(self.img_size, Image.BILINEAR)

        # Load Mask (Single-channel Class IDs)
        mask = Image.open(self.mask_paths[idx]).convert("L")
        mask = mask.resize(self.img_size, Image.NEAREST)

        # Data Augmentation (Random Horizontal Flip)
        if self.transform and np.random.rand() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        # Convert Image to Tensor [3, H, W] normalized to [0, 1]
        image_tensor = TF.to_tensor(image)
        # Normalize with ImageNet stats
        image_tensor = TF.normalize(image_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        # Convert Mask to LongTensor [H, W] with integer class indices
        mask_array = np.array(mask, dtype=np.int64)
        mask_tensor = torch.from_numpy(mask_array).long()

        return image_tensor, mask_tensor


class SyntheticSegmentationDataset(Dataset):
    """
    Generates synthetic geometric scene images with ground truth masks for training and testing.
    Classes: 0: Background, 1: Road, 2: Building, 3: Vehicle, 4: Vegetation
    """

    def __init__(self, num_samples: int = 100, img_size: Tuple[int, int] = (128, 128)):
        self.num_samples = num_samples
        self.img_size = img_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        h, w = self.img_size
        # Create blank canvas (Class 0: Sky/Background - Gray/Blue)
        image = np.full((h, w, 3), [135, 206, 235], dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.int64)

        # Class 1: Road (Bottom region - Dark Gray)
        road_start = int(h * 0.6)
        image[road_start:, :] = [60, 60, 60]
        mask[road_start:, :] = 1

        # Class 2: Buildings (Middle Rectangles - Brown/Brick)
        np.random.seed(idx)
        b_x1 = int(w * 0.1)
        b_x2 = int(w * 0.4)
        b_y1 = int(h * 0.2)
        image[b_y1:road_start, b_x1:b_x2] = [178, 34, 34]
        mask[b_y1:road_start, b_x1:b_x2] = 2

        # Class 4: Trees / Vegetation (Green circles/rectangles)
        v_x1 = int(w * 0.7)
        v_x2 = int(w * 0.9)
        v_y1 = int(h * 0.35)
        image[v_y1:road_start, v_x1:v_x2] = [34, 139, 34]
        mask[v_y1:road_start, v_x1:v_x2] = 4

        # Class 3: Vehicle (On the road - Yellow box)
        veh_x1 = int(w * 0.4)
        veh_x2 = int(w * 0.6)
        veh_y1 = int(h * 0.7)
        veh_y2 = int(h * 0.85)
        image[veh_y1:veh_y2, veh_x1:veh_x2] = [255, 215, 0]
        mask[veh_y1:veh_y2, veh_x1:veh_x2] = 3

        # Add Gaussian noise
        noise = np.random.normal(0, 5, (h, w, 3)).astype(np.int16)
        noisy_image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Convert to Tensors
        img_pil = Image.fromarray(noisy_image)
        img_tensor = TF.to_tensor(img_pil)
        img_tensor = TF.normalize(img_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        mask_tensor = torch.from_numpy(mask).long()
        return img_tensor, mask_tensor
