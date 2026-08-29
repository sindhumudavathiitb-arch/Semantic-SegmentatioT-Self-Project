"""
Utility functions for segmentation visualization, color masks, and image transformations.
"""

from typing import Dict, Tuple, List
import io
import base64
import numpy as np
from PIL import Image

# Default Semantic Class Names & RGB Palette
CLASS_PALETTE: Dict[int, Tuple[str, Tuple[int, int, int]]] = {
    0: ("Background / Sky", (135, 206, 235)),  # Sky Blue
    1: ("Road / Street", (128, 128, 128)),     # Gray
    2: ("Building / Structure", (178, 34, 34)), # Brick Red
    3: ("Vehicle / Car", (255, 215, 0)),        # Gold Yellow
    4: ("Vegetation / Trees", (34, 139, 34))    # Forest Green
}


def mask_to_color_image(mask: np.ndarray) -> Image.Image:
    """
    Convert a 2D integer class mask [H, W] into an RGB Image [H, W, 3].
    """
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, (_, color) in CLASS_PALETTE.items():
        color_mask[mask == class_id] = color

    return Image.fromarray(color_mask)


def overlay_mask_on_image(
    image: Image.Image,
    mask: np.ndarray,
    alpha: float = 0.5,
    selected_classes: List[int] = None
) -> Image.Image:
    """
    Create a blended overlay of the segmentation color mask on top of the original image.
    """
    image_rgb = image.convert("RGB")
    w, h = image_rgb.size
    
    # Resize mask to match image size if necessary
    if mask.shape != (h, w):
        mask_pil = Image.fromarray(mask.astype(np.uint8)).resize((w, h), Image.NEAREST)
        mask = np.array(mask_pil)

    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, (_, color) in CLASS_PALETTE.items():
        if selected_classes is None or class_id in selected_classes:
            color_mask[mask == class_id] = color

    mask_img = Image.fromarray(color_mask)
    return Image.blend(image_rgb, mask_img, alpha=alpha)


def image_to_base64(img: Image.Image, format: str = "PNG") -> str:
    """Encode PIL Image to base64 string."""
    buffered = io.BytesIO()
    img.save(buffered, format=format)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def base64_to_image(b64_str: str) -> Image.Image:
    """Decode base64 string to PIL Image."""
    img_data = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(img_data))
