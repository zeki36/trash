"""Model definitions for TrashNet classification.

Includes all baseline, initial, and future-work architectures from Progress Report:
  - simple_cnn         : 3 Conv2D+ReLU+MaxPool + 2 Dense layers (from scratch)
  - resnet50           : Pretrained ResNet-50 (primary model, 2-stage fine-tuning)
  - mobilenet_v3_small : Pretrained MobileNetV3-Small (lightweight IoT/edge)
  - mobilenet_v3_large : Pretrained MobileNetV3-Large (edge balance)
  - efficientnet_b0    : Pretrained EfficientNet-B0 (high efficiency)
  - efficientnet_b2    : Pretrained EfficientNet-B2 (higher capacity efficient CNN)
  - vit_b_16           : Pretrained Vision Transformer ViT-B/16 (global self-attention)

Also provides Grad-CAM target layer selection and latency/parameter benchmarking.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from src.config import CLASS_NAMES, IMAGE_SIZE

SUPPORTED_MODELS: List[str] = [
    "simple_cnn",
    "resnet50",
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "efficientnet_b0",
    "efficientnet_b2",
    "vit_b_16",
]


# ---------------------------------------------------------------------------
# Baseline Deep Learning Model: Simple CNN (Progress Report Section 3)
# ---------------------------------------------------------------------------
class SimpleCNN(nn.Module):
    """3-layer convolutional baseline trained from scratch.

    Architecture matches Progress Report Section 3:
      - 3 blocks of Conv2D -> ReLU -> MaxPool2d
      - AdaptiveAvgPool2d -> Flatten -> 2 Fully Connected (Dense) layers
    """

    def __init__(self, num_classes: int = len(CLASS_NAMES), dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# Model Factory
# ---------------------------------------------------------------------------
def build_model(
    model_name: str,
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Instantiate a supported TrashNet model with a custom classification head."""
    name = model_name.lower()

    if name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes, dropout=dropout)

    if name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-2] = nn.Dropout(p=dropout)
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-2] = nn.Dropout(p=dropout)
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if name == "efficientnet_b2":
        weights = models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b2(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if name == "vit_b_16":
        weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        model = models.vit_b_16(weights=weights)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(f"Unknown model '{model_name}'. Supported: {SUPPORTED_MODELS}")


# ---------------------------------------------------------------------------
# Two-Stage Transfer Learning Freeze / Unfreeze Helpers
# ---------------------------------------------------------------------------
def freeze_backbone(model: nn.Module, model_name: str) -> None:
    """Freeze all backbone weights and leave only the classification head trainable."""
    name = model_name.lower()
    if name == "simple_cnn":
        return

    for param in model.parameters():
        param.requires_grad = False

    if name == "resnet50":
        head = model.fc
    elif name in {"mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0", "efficientnet_b2"}:
        head = model.classifier
    elif name == "vit_b_16":
        head = model.heads
    else:
        return

    for param in head.parameters():
        param.requires_grad = True


def unfreeze_last_blocks(model: nn.Module, model_name: str) -> None:
    """Unfreeze the final feature blocks for Stage 2 fine-tuning."""
    name = model_name.lower()
    if name == "simple_cnn":
        return

    if name == "resnet50":
        for module in [model.layer3, model.layer4, model.fc]:
            for param in module.parameters():
                param.requires_grad = True
    elif name in {"mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0", "efficientnet_b2"}:
        # Unfreeze last 30% of feature blocks + classifier
        num_blocks = len(model.features)
        start = max(0, int(num_blocks * 0.7))
        for idx in range(start, num_blocks):
            for param in model.features[idx].parameters():
                param.requires_grad = True
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif name == "vit_b_16":
        # Unfreeze last 3 encoder layers + layer norm + head
        layers = model.encoder.layers
        for layer in layers[-3:]:
            for param in layer.parameters():
                param.requires_grad = True
        for param in model.encoder.ln.parameters():
            param.requires_grad = True
        for param in model.heads.parameters():
            param.requires_grad = True


def get_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Return the final convolutional layer suitable for Grad-CAM visualization."""
    name = model_name.lower()
    if name == "simple_cnn":
        return model.features[-4]  # Last Conv2d block
    if name == "resnet50":
        return model.layer4[-1].conv3
    if name in {"mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0", "efficientnet_b2"}:
        return model.features[-1]
    raise ValueError(f"Grad-CAM target layer not configured for '{model_name}' (CNN models supported).")


# ---------------------------------------------------------------------------
# Efficiency Metrics (Accuracy-Latency Matrix for IoT / Smart Recycling)
# ---------------------------------------------------------------------------
def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_model_size_mb(model: nn.Module) -> float:
    """Estimate in-memory float32 weight size in MB."""
    bytes_total = sum(p.numel() * p.element_size() for p in model.parameters())
    return round(bytes_total / (1024 ** 2), 2)


def benchmark_latency(
    model: nn.Module,
    device: torch.device,
    image_size: int = IMAGE_SIZE,
    warmup: int = 10,
    runs: int = 50,
) -> Dict[str, float]:
    """Measure single-image inference latency (ms) and FPS."""
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        _sync()

        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(dummy)
            _sync()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(times_ms))
    std_ms = float(np.std(times_ms))
    fps = 1000.0 / max(mean_ms, 1e-6)
    return {
        "latency_ms_mean": round(mean_ms, 2),
        "latency_ms_std": round(std_ms, 2),
        "fps": round(fps, 1),
    }
