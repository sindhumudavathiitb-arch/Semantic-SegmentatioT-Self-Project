"""
Sample Data Generator: Generates synthetic test images for segmentation demo
"""

import os
import numpy as np
from PIL import Image


def generate_scenes(output_dir: str = "data/samples") -> None:
    os.makedirs(output_dir, exist_ok=True)
    w, h = 384, 256

    # Scene 1: Urban Highway
    img1 = np.full((h, w, 3), [135, 206, 235], dtype=np.uint8)  # Sky
    img1[int(h * 0.6):, :] = [50, 50, 50]  # Road
    img1[int(h * 0.25):int(h * 0.6), int(w * 0.1):int(w * 0.45)] = [180, 50, 50]  # Building
    img1[int(h * 0.35):int(h * 0.6), int(w * 0.7):int(w * 0.95)] = [34, 139, 34]  # Trees
    img1[int(h * 0.68):int(h * 0.85), int(w * 0.45):int(w * 0.65)] = [255, 215, 0]  # Car
    Image.fromarray(img1).save(os.path.join(output_dir, "urban_highway.png"))

    # Scene 2: Cityscape Boulevard
    img2 = np.full((h, w, 3), [120, 190, 240], dtype=np.uint8)  # Sky
    img2[int(h * 0.55):, :] = [70, 70, 75]  # Road
    img2[int(h * 0.15):int(h * 0.55), int(w * 0.05):int(w * 0.35)] = [160, 40, 40]  # Tower 1
    img2[int(h * 0.2):int(h * 0.55), int(w * 0.65):int(w * 0.9)] = [140, 60, 60]  # Tower 2
    img2[int(h * 0.4):int(h * 0.55), int(w * 0.4):int(w * 0.6)] = [40, 160, 40]  # Park
    img2[int(h * 0.72):int(h * 0.88), int(w * 0.2):int(w * 0.38)] = [240, 200, 20]  # Vehicle 1
    img2[int(h * 0.65):int(h * 0.78), int(w * 0.65):int(w * 0.8)] = [220, 180, 30]  # Vehicle 2
    Image.fromarray(img2).save(os.path.join(output_dir, "cityscape_boulevard.png"))

    print(f"[✔] Generated sample demo scenes in: {output_dir}")


if __name__ == "__main__":
    generate_scenes()
