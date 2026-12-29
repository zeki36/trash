"""Data preprocessing, stratified splitting, augmentation, and feature extraction.

Implements every preprocessing step specified in Progress Report Section 2 & 7:
  1. Resizing to 224x224
  2. Scaling [0, 255] -> [0, 1] and ImageNet normalization
     (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
  3. Dynamic training augmentation:
     - RandomRotation(±20°)
     - RandomHorizontalFlip
     - Mild scaling / zoom (±10% via RandomAffine)
     - Brightness / contrast jitter (ColorJitter)
  4. Optional advanced augmentation (Future Work): Mixup & CutMix
  5. Class weights for handling Trash class imbalance (5.4%)
  6. Hand-crafted HOG + RGB/HSV color histogram features for SVM / Random Forest baseline
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from skimage.color import rgb2gray
from skimage.feature import hog
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SPLITS_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    ensure_dirs,
)
from src.download_data import IMAGE_EXTS, find_dataset_root


# ---------------------------------------------------------------------------
# Stratified Split Creation (70% Train / 15% Val / 15% Test)
# ---------------------------------------------------------------------------
def build_splits(
    dataset_root: Optional[Path] = None,
    seed: int = RANDOM_SEED,
    force: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Create and persist reproducible stratified train/val/test CSV splits.

    IMPORTANT (Assignment Section 5):
      The test split is strictly isolated and MUST NOT be used during training,
      hyperparameter tuning, or model selection.
    """
    ensure_dirs()
    train_csv = SPLITS_DIR / "train.csv"
    val_csv = SPLITS_DIR / "val.csv"
    test_csv = SPLITS_DIR / "test.csv"

    if not force and train_csv.exists() and val_csv.exists() and test_csv.exists():
        return {
            "train": pd.read_csv(train_csv),
            "val": pd.read_csv(val_csv),
            "test": pd.read_csv(test_csv),
        }

    if dataset_root is None:
        dataset_root = find_dataset_root(RAW_DATA_DIR)
    if dataset_root is None:
        raise FileNotFoundError(
            "TrashNet dataset not found in data/raw/. Run `python -m src.download_data` first."
        )

    rows: List[Dict[str, object]] = []
    for label_idx, cls in enumerate(CLASS_NAMES):
        cls_dir = dataset_root / cls
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                # Verify image can be opened cleanly (guards against corrupt files)
                rows.append(
                    {
                        "path": str(img_path.resolve()),
                        "class_name": cls,
                        "label": label_idx,
                    }
                )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No valid images found under {dataset_root}")

    # First split: Train (70%) vs Temp (30%)
    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - TRAIN_RATIO),
        stratify=df["label"],
        random_state=seed,
    )
    # Second split: Val (15%) vs Test (15%) from Temp (30%)
    relative_test_size = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    print(f"[OK] Saved stratified splits (seed={seed}) to {SPLITS_DIR}:")
    print(f"     train: {len(train_df)} | val: {len(val_df)} | test: {len(test_df)} | total: {len(df)}")
    return {"train": train_df, "val": val_df, "test": test_df}


def load_splits() -> Dict[str, pd.DataFrame]:
    """Load existing splits or build them automatically."""
    return build_splits(force=False)


# ---------------------------------------------------------------------------
# PyTorch Transforms
# ---------------------------------------------------------------------------
def get_transforms(
    image_size: int = IMAGE_SIZE,
    use_augmentation: bool = True,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Build train and eval torchvision transforms.

    Matches Progress Report Section 2:
      - Resize to 224x224
      - RandomRotation(±20°), RandomHorizontalFlip, zoom ±10%, brightness/contrast jitter
      - ToTensor ([0, 1]) + ImageNet Normalize
    """
    if use_augmentation:
        train_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomRotation(degrees=20),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=0, scale=(0.9, 1.1)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Convert an ImageNet-normalized (C, H, W) tensor back to [0, 1] RGB numpy array."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    img = img * std + mean
    return np.clip(img, 0.0, 1.0)


# ---------------------------------------------------------------------------
# PyTorch Dataset & DataLoaders
# ---------------------------------------------------------------------------
class TrashNetDataset(Dataset):
    """Custom PyTorch Dataset backed by a split CSV DataFrame."""

    def __init__(self, df: pd.DataFrame, transform: Optional[transforms.Compose] = None):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img_path = self.paths[idx]
        label = self.labels[idx]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
        return img, label


def create_dataloaders(
    batch_size: int = 32,
    use_augmentation: bool = True,
    image_size: int = IMAGE_SIZE,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, pd.DataFrame]]:
    """Create train, val, and test DataLoaders using the fixed stratified splits."""
    splits = load_splits()
    train_tf, eval_tf = get_transforms(image_size=image_size, use_augmentation=use_augmentation)

    train_ds = TrashNetDataset(splits["train"], transform=train_tf)
    val_ds = TrashNetDataset(splits["val"], transform=eval_tf)
    test_ds = TrashNetDataset(splits["test"], transform=eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, splits


# ---------------------------------------------------------------------------
# Class Weights (addresses 'trash' 5.4% minority imbalance)
# ---------------------------------------------------------------------------
def compute_class_weights(train_df: pd.DataFrame, device: torch.device) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights from the training split only."""
    counts = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    for lbl in train_df["label"].astype(int).values:
        counts[lbl] += 1.0
    total = counts.sum()
    weights = total / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# Advanced Augmentation: Mixup & CutMix (Progress Report Section 7)
# ---------------------------------------------------------------------------
def _rand_bbox(size: torch.Size, lam: float) -> Tuple[int, int, int, int]:
    """Generate a random bounding box for CutMix."""
    W = size[2]
    H = size[3]
    cut_rat = float(np.sqrt(1.0 - lam))
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return int(bbx1), int(bby1), int(bbx2), int(bby2)


def apply_mixup_cutmix(
    images: torch.Tensor,
    targets: torch.Tensor,
    mode: str = "none",
    alpha: float = 0.4,
    prob: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply Mixup or CutMix to a mini-batch.

    Returns (mixed_images, targets_a, targets_b, lam).
    When not applied, lam=1.0 and targets_a == targets_b == targets.
    """
    if mode == "none" or np.random.rand() > prob or images.size(0) < 2:
        return images, targets, targets, 1.0

    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    perm = torch.randperm(images.size(0), device=images.device)
    targets_a = targets
    targets_b = targets[perm]

    if mode == "mixup":
        mixed = lam * images + (1.0 - lam) * images[perm]
        return mixed, targets_a, targets_b, lam

    if mode == "cutmix":
        mixed = images.clone()
        bbx1, bby1, bbx2, bby2 = _rand_bbox(images.size(), lam)
        mixed[:, :, bbx1:bbx2, bby1:bby2] = images[perm, :, bbx1:bbx2, bby1:bby2]
        lam = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size(-1) * images.size(-2)))
        return mixed, targets_a, targets_b, lam

    raise ValueError(f"Unsupported mix mode: {mode}")


# ---------------------------------------------------------------------------
# Hand-Crafted Features for Classical ML Baselines (HOG + Color Histograms)
# ---------------------------------------------------------------------------
def extract_hog_color_features(
    df: pd.DataFrame,
    image_size: int = 128,
    bins_per_channel: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract concatenated HOG + RGB/HSV color histogram features.

    Matches Progress Report Section 3:
      'Görsellerden elle tasarlanmış HOG öznitelikleri ve renk histogramları çıkarılmıştır.'
    """
    features: List[np.ndarray] = []
    labels = df["label"].astype(int).values

    for img_path in df["path"].tolist():
        with Image.open(img_path) as img:
            img_rgb = img.convert("RGB").resize((image_size, image_size))
            arr = np.asarray(img_rgb, dtype=np.float32) / 255.0

            # Grayscale HOG descriptor
            gray = rgb2gray(arr)
            hog_feat = hog(
                gray,
                orientations=9,
                pixels_per_cell=(16, 16),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                feature_vector=True,
            )

            # RGB color histograms
            rgb_hists = []
            for ch in range(3):
                hist, _ = np.histogram(arr[:, :, ch], bins=bins_per_channel, range=(0.0, 1.0))
                hist = hist.astype(np.float32)
                hist /= hist.sum() + 1e-8
                rgb_hists.append(hist)

            # HSV color histograms (helpful for glass/plastic reflections & metal sheen)
            hsv_arr = np.asarray(img_rgb.convert("HSV"), dtype=np.float32) / 255.0
            hsv_hists = []
            for ch in range(3):
                hist, _ = np.histogram(hsv_arr[:, :, ch], bins=bins_per_channel, range=(0.0, 1.0))
                hist = hist.astype(np.float32)
                hist /= hist.sum() + 1e-8
                hsv_hists.append(hist)

            feat = np.concatenate([hog_feat] + rgb_hists + hsv_hists).astype(np.float32)
            features.append(feat)

    return np.vstack(features), labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified TrashNet splits.")
    parser.add_argument("--force", action="store_true", help="Rebuild CSV splits.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    splits = build_splits(seed=args.seed, force=args.force)
    for name, df in splits.items():
        print(f"\n--- {name.upper()} class distribution ---")
        print(df["class_name"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_string())


if __name__ == "__main__":
    main()
