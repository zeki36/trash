"""Centralized configuration for reproducibility, paths, and hyperparameters.

Project: Derin Öğrenme Tabanlı Atık Sınıflandırma ve Otomatik Ayrıştırma Sistemi
Authors: İrem Şen (240711030) | Berika Polat (240711023)
Course : Deep Learning — Atatürk Üniversitesi
"""

from __future__ import annotations

import os
import platform
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
EDA_DIR = RESULTS_DIR / "eda"
PLOTS_DIR = RESULTS_DIR / "plots"
METRICS_DIR = RESULTS_DIR / "metrics"
ERRORS_DIR = RESULTS_DIR / "errors"
GRADCAM_DIR = RESULTS_DIR / "gradcam"

ALL_DIRS = [
    DATA_DIR,
    RAW_DATA_DIR,
    SPLITS_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    EDA_DIR,
    PLOTS_DIR,
    METRICS_DIR,
    ERRORS_DIR,
    GRADCAM_DIR,
]


def ensure_dirs() -> None:
    """Create all expected project output directories if missing."""
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Dataset Constants (TrashNet — Thung & Yang, 2016)
# ---------------------------------------------------------------------------
CLASS_NAMES: List[str] = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

CLASS_LABELS_TR: Dict[str, str] = {
    "cardboard": "Karton",
    "glass": "Cam",
    "metal": "Metal",
    "paper": "Kağıt",
    "plastic": "Plastik",
    "trash": "Genel Çöp",
}

RECYCLING_BINS_TR: Dict[str, str] = {
    "cardboard": "Mavi Kutu (Kağıt / Karton Geri Dönüşüm)",
    "paper": "Mavi Kutu (Kağıt / Karton Geri Dönüşüm)",
    "glass": "Yeşil Kutu (Cam Geri Dönüşüm)",
    "plastic": "Sarı Kutu (Plastik Geri Dönüşüm)",
    "metal": "Gri Kutu (Metal Geri Dönüşüm)",
    "trash": "Siyah Kutu (Geri Dönüştürülemeyen Genel Çöp)",
}

# ImageNet statistical normalization parameters (as documented in Progress Report)
IMAGE_SIZE: int = 224
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# Split ratios (as documented in Progress Report: 70% / 15% / 15%)
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Random seed for full reproducibility
RANDOM_SEED: int = 42


# ---------------------------------------------------------------------------
# Default Training Hyperparameters (Progress Report Section 4)
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    """Hyperparameter configuration for training a deep learning model."""

    model_name: str = "resnet50"
    epochs: int = 30
    stage1_epochs: int = 8  # Frozen backbone warm-up for transfer learning
    batch_size: int = 32
    lr: float = 1e-4
    stage1_lr: float = 1e-3
    weight_decay: float = 1e-2
    optimizer: str = "adamw"  # "adamw" | "adam" | "sgd"
    scheduler: str = "cosine"  # "cosine" | "step" | "none"
    dropout: float = 0.3
    use_class_weights: bool = True
    use_augmentation: bool = True
    mix_mode: str = "none"  # "none" | "mixup" | "cutmix"
    mix_alpha: float = 0.4
    mix_prob: float = 0.5
    early_stopping_patience: int = 8
    two_stage: bool = True
    pretrained: bool = True
    num_workers: int = 0  # Safe default on macOS / MPS
    seed: int = RANDOM_SEED
    label_smoothing: float = 0.0
    run_tag: str = ""
    extra: Dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Reproducibility & Hardware Utilities
# ---------------------------------------------------------------------------
def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device():
    """Select the best available accelerator (CUDA > Apple MPS > CPU)."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_environment_info() -> Dict[str, str]:
    """Return runtime environment details for reproducibility reporting."""
    info: Dict[str, str] = {
        "python_version": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "random_seed": str(RANDOM_SEED),
    }
    try:
        import torch
        import torchvision

        info["torch_version"] = torch.__version__
        info["torchvision_version"] = torchvision.__version__
        device = get_device()
        info["device"] = str(device)
        if device.type == "cuda":
            info["gpu_name"] = torch.cuda.get_device_name(0)
        elif device.type == "mps":
            info["gpu_name"] = "Apple Silicon GPU (MPS)"
        else:
            info["gpu_name"] = "CPU"
    except ImportError:
        info["torch_version"] = "not installed"
    return info
