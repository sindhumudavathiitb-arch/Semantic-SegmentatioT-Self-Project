"""
Inference and Mask Generation Pipeline for Semantic Segmentation
"""

import time
import os
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

from src.model import UNet, get_model
from src.utils import CLASS_PALETTE, mask_to_color_image, overlay_mask_on_image


class SegmentationInference:
    """Production inference engine for semantic segmentation."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        model: Optional[UNet] = None,
        device: Optional[str] = None,
        num_classes: int = 5
    ):
        self.num_classes = num_classes
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if model is not None:
            self.model = model.to(self.device)
        elif model_path and os.path.exists(model_path):
            self.model = get_model(num_classes=num_classes)
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
            self.model.to(self.device)
        else:
            # Initialize configured architecture
            self.model = get_model(num_classes=num_classes).to(self.device)

        self.model.eval()

    def predict(
        self,
        image: Image.Image,
        target_size: Tuple[int, int] = (256, 256),
        alpha: float = 0.5,
        selected_classes: Optional[List[int]] = None
    ) -> Dict[str, Any]:
        """
        Run segmentation forward pass on an input PIL image.
        """
        orig_w, orig_h = image.size
        resized_img = image.resize(target_size, Image.BILINEAR)

        # Preprocess input tensor
        img_tensor = TF.to_tensor(resized_img)
        img_tensor = TF.normalize(img_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        img_tensor = img_tensor.unsqueeze(0).to(self.device)

        # Inference
        start_time = time.time()
        with torch.no_grad():
            logits = self.model(img_tensor)  # [1, C, H, W]
            probs = torch.softmax(logits, dim=1)
            pred_classes = torch.argmax(probs, dim=1).squeeze(0).cpu().numpy()  # [H, W]
        latency_ms = (time.time() - start_time) * 1000.0

        # Resize prediction mask back to original image dimensions
        pred_mask_pil = Image.fromarray(pred_classes.astype(np.uint8)).resize((orig_w, orig_h), Image.NEAREST)
        final_mask = np.array(pred_mask_pil)

        # Class distribution analytics
        total_pixels = orig_w * orig_h
        distribution = {}
        for class_id, (name, _) in CLASS_PALETTE.items():
            count = int((final_mask == class_id).sum())
            percentage = round((count / total_pixels) * 100.0, 2)
            distribution[name] = {
                "class_id": class_id,
                "pixel_count": count,
                "percentage": percentage
            }

        # Generate color visualizations
        color_mask = mask_to_color_image(final_mask)
        overlay = overlay_mask_on_image(image, final_mask, alpha=alpha, selected_classes=selected_classes)

        return {
            "mask_array": final_mask,
            "color_mask_pil": color_mask,
            "overlay_pil": overlay,
            "class_distribution": distribution,
            "latency_ms": round(latency_ms, 2),
            "image_size": (orig_w, orig_h)
        }
