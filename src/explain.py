"""Grad-CAM Explainable AI implementation in pure PyTorch (Assignment Section 13).

Answers: 'What evidence in the input caused the model to make its prediction?'
Works on CNN backbones (SimpleCNN, ResNet-50, MobileNetV3, EfficientNet).
"""

from __future__ import annotations

from typing import Optional, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import get_gradcam_target_layer


class GradCAM:
    """Minimal, dependency-free Grad-CAM extractor using forward/backward hooks."""

    def __init__(self, model: nn.Module, model_name: str):
        self.model = model
        self.target_layer = get_gradcam_target_layer(model, model_name)
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """Compute normalized [0, 1] Grad-CAM heatmap for a single image tensor (1, C, H, W).

        Returns (cam_heatmap_HxW, predicted_class_idx, confidence_prob).
        """
        self.model.eval()
        self.model.zero_grad()

        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)
        pred_class = int(probs.argmax(dim=1).item())
        conf = float(probs[0, pred_class].item())
        cls_idx = pred_class if target_class is None else target_class

        score = logits[0, cls_idx]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        # Global-average-pool gradients over spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Upsample to input resolution
        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam[0, 0].cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np, pred_class, conf

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def overlay_cam(rgb_img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] RGB image (H, W, 3) with a [0, 1] Grad-CAM heatmap (H, W)."""
    cmap = matplotlib.colormaps["jet"]
    heatmap = cmap(cam)[:, :, :3]
    blended = (1.0 - alpha) * rgb_img + alpha * heatmap
    return np.clip(blended, 0.0, 1.0)
