"""Single-image and folder inference CLI for automatic waste sorting.

Predicts:
  - Waste class (EN + TR)
  - Confidence score & Top-3 probabilities
  - Target recycling bin (Akıllı Geri Dönüşüm Kutusu yönlendirmesi)
  - Inference latency (ms)
  - Optional Grad-CAM explainability visualization
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.config import (
    CLASS_LABELS_TR,
    CLASS_NAMES,
    GRADCAM_DIR,
    IMAGE_SIZE,
    RECYCLING_BINS_TR,
    ensure_dirs,
    get_device,
)
from src.download_data import IMAGE_EXTS
from src.explain import GradCAM, overlay_cam
from src.model import build_model
from src.preprocessing import denormalize, get_transforms


def load_trained_model(checkpoint_path: Path, device: torch.device):
    """Load model architecture & trained weights from a checkpoint file."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    class_names = ckpt.get("class_names", CLASS_NAMES)
    dropout = float(ckpt.get("config", {}).get("dropout", 0.3))

    model = build_model(model_name, num_classes=len(class_names), pretrained=False, dropout=dropout).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, model_name, class_names


def predict_image(
    model: torch.nn.Module,
    model_name: str,
    class_names: List[str],
    image_path: Path,
    device: torch.device,
    save_gradcam: bool = False,
) -> Dict[str, object]:
    """Run inference on a single image and return structured prediction metadata."""
    _, eval_tf = get_transforms(image_size=IMAGE_SIZE, use_augmentation=False)
    with Image.open(image_path) as img:
        tensor = eval_tf(img.convert("RGB")).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    top3_idx = np.argsort(-probs)[:3]
    pred_idx = int(top3_idx[0])
    pred_cls = class_names[pred_idx]
    conf = float(probs[pred_idx])

    gradcam_path: Optional[str] = None
    if save_gradcam and model_name.lower() != "vit_b_16":
        ensure_dirs()
        cam_engine = GradCAM(model, model_name)
        cam, _, _ = cam_engine.generate(tensor, target_class=pred_idx)
        cam_engine.close()

        rgb_np = denormalize(tensor[0])
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
        axes[0].imshow(rgb_np)
        axes[0].set_title(f"Girdi: {image_path.name}", fontsize=10)
        axes[0].axis("off")
        axes[1].imshow(overlay_cam(rgb_np, cam, alpha=0.45))
        axes[1].set_title(
            f"Tahmin: {pred_cls} ({CLASS_LABELS_TR.get(pred_cls, pred_cls)}) — %{conf * 100:.1f}",
            fontsize=10,
            fontweight="bold",
        )
        axes[1].axis("off")
        plt.tight_layout()
        out_file = GRADCAM_DIR / f"inference_{image_path.stem}_{model_name}.png"
        plt.savefig(out_file, dpi=150)
        plt.close(fig)
        gradcam_path = str(out_file)

    return {
        "image": str(image_path),
        "predicted_class": pred_cls,
        "predicted_label_tr": CLASS_LABELS_TR.get(pred_cls, pred_cls),
        "confidence": round(conf, 4),
        "recycling_bin": RECYCLING_BINS_TR.get(pred_cls, "Genel Çöp"),
        "latency_ms": round(latency_ms, 2),
        "top3": [
            {"class": class_names[int(i)], "prob": round(float(probs[int(i)]), 4)}
            for i in top3_idx
        ],
        "gradcam_path": gradcam_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict waste class & recycling bin for an image or folder.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained .pt model checkpoint.")
    parser.add_argument("--image", type=str, required=True, help="Image file path or directory of images.")
    parser.add_argument("--gradcam", action="store_true", help="Save Grad-CAM explanation figure.")
    args = parser.parse_args()

    device = get_device()
    ckpt_path = Path(args.checkpoint)
    target_path = Path(args.image)

    model, model_name, class_names = load_trained_model(ckpt_path, device)
    images = (
        sorted([p for p in target_path.iterdir() if p.suffix.lower() in IMAGE_EXTS])
        if target_path.is_dir()
        else [target_path]
    )

    if not images:
        raise FileNotFoundError(f"No valid image files found at: {target_path}")

    print(f"\n[INFERENCE] Model: {model_name} | Device: {device} | Images: {len(images)}\n")
    for img_p in images:
        res = predict_image(model, model_name, class_names, img_p, device, save_gradcam=args.gradcam)
        top3_fmt = ", ".join([f"{t['class']} (%{t['prob']*100:.1f})" for t in res["top3"]])
        print(f"• {img_p.name}")
        print(f"  Sınıf       : {res['predicted_class']} ({res['predicted_label_tr']}) — %{res['confidence']*100:.2f}")
        print(f"  Yönlendirme : {res['recycling_bin']}")
        print(f"  Top-3       : {top3_fmt}")
        print(f"  Gecikme     : {res['latency_ms']:.2f} ms")
        if res["gradcam_path"]:
            print(f"  Grad-CAM    : {res['gradcam_path']}")
        print()


if __name__ == "__main__":
    main()
