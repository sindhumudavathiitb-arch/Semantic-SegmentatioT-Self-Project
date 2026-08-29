"""
Training and Validation Workflow for Semantic Segmentation U-Net
"""

import os
import json
import argparse
import time
import torch
from torch.utils.data import DataLoader, random_split

from src.model import get_model
from src.dataset import SyntheticSegmentationDataset
from src.losses import CombinedLoss
from src.metrics import calculate_mean_iou, calculate_dice_score, calculate_pixel_accuracy


def train_segmentation(
    epochs: int = 5,
    batch_size: int = 4,
    lr: float = 1e-3,
    num_samples: int = 60,
    img_size: int = 128,
    save_dir: str = "models",
    device: str = "cpu"
) -> None:
    print(f"[*] Initializing U-Net Training Pipeline on device: {device}")
    os.makedirs(save_dir, exist_ok=True)

    # Dataset & Loaders
    dataset = SyntheticSegmentationDataset(num_samples=num_samples, img_size=(img_size, img_size))
    train_len = int(0.8 * len(dataset))
    val_len = len(dataset) - train_len
    train_set, val_set = random_split(dataset, [train_len, val_len], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    # Model, Loss, Optimizer
    model = get_model(num_classes=5, in_channels=3).to(device)
    criterion = CombinedLoss(ce_weight=0.5, dice_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    print(f"[*] Training on {train_len} samples | Validating on {val_len} samples")
    best_miou = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        train_loss /= train_len

        # Validation Step
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)

                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item() * images.size(0)

                preds = torch.argmax(outputs, dim=1)
                all_preds.append(preds.cpu())
                all_targets.append(masks.cpu())

        val_loss /= val_len
        preds_tensor = torch.cat(all_preds, dim=0)
        targets_tensor = torch.cat(all_targets, dim=0)

        pix_acc = calculate_pixel_accuracy(preds_tensor, targets_tensor)
        miou = calculate_mean_iou(preds_tensor, targets_tensor, num_classes=5)
        dice = calculate_dice_score(preds_tensor, targets_tensor, num_classes=5)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Pixel Acc: {pix_acc*100:.2f}% | mIoU: {miou:.4f} | Dice: {dice:.4f}")

        if miou >= best_miou:
            best_miou = miou
            checkpoint_path = os.path.join(save_dir, "unet_segmentation.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "miou": miou,
                "dice": dice,
                "pixel_accuracy": pix_acc
            }, checkpoint_path)

    # Save final metrics
    metrics_path = os.path.join(save_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_architecture": "U-Net",
            "num_classes": 5,
            "best_miou": round(best_miou, 4),
            "dice_score": round(dice, 4),
            "pixel_accuracy": round(pix_acc, 4),
            "classes": ["Background/Sky", "Road", "Building", "Vehicle", "Vegetation"]
        }, f, indent=2)

    print(f"\n[✔] Training finished! Model checkpoint saved to: {checkpoint_path}")
    print(f"[✔] Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train U-Net for Semantic Segmentation")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--samples", type=int, default=60, help="Number of synthetic samples")
    parser.add_argument("--img-size", type=int, default=128, help="Image resolution dimension")
    parser.add_argument("--save-dir", type=str, default="models", help="Directory to save checkpoint")

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_segmentation(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_samples=args.samples,
        img_size=args.img_size,
        save_dir=args.save_dir,
        device=device
    )
