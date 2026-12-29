"""Training pipelines for both classical ML baselines and deep learning models.

Supports:
  1. Classical ML Baselines (HOG + Color Histograms -> SVM & Random Forest)
  2. Deep Learning Models (SimpleCNN, ResNet-50, MobileNetV3, EfficientNet, ViT-B/16)
     with:
       - Two-stage transfer learning (frozen head warm-up -> unfrozen fine-tuning)
       - AdamW / Adam / SGD optimizers
       - Cosine Annealing / StepLR schedulers
       - Inverse-frequency Class Weights for Trash imbalance
       - Dynamic augmentation + optional Mixup / CutMix
       - Early stopping & best checkpoint selection strictly by VALIDATION metrics
       - Training/validation loss & accuracy curves + overfitting gap diagnostics
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn
from tqdm import tqdm

from src.config import (
    CLASS_NAMES,
    METRICS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    RANDOM_SEED,
    TrainConfig,
    ensure_dirs,
    get_device,
    set_seed,
)
from src.model import (
    SUPPORTED_MODELS,
    build_model,
    count_parameters,
    estimate_model_size_mb,
    freeze_backbone,
    unfreeze_last_blocks,
)
from src.preprocessing import (
    apply_mixup_cutmix,
    compute_class_weights,
    create_dataloaders,
    extract_hog_color_features,
    load_splits,
)


# ---------------------------------------------------------------------------
# 1. Classical ML Baselines (HOG + Color Histograms -> SVM & Random Forest)
# ---------------------------------------------------------------------------
def train_classical_baselines(seed: int = RANDOM_SEED) -> Dict[str, Dict[str, object]]:
    """Train HOG+Color Histogram SVM and Random Forest baselines (Progress Report Section 3)."""
    ensure_dirs()
    set_seed(seed)
    splits = load_splits()

    print("\n[INFO] Extracting HOG + RGB/HSV color histogram features...")
    t0 = time.perf_counter()
    X_train, y_train = extract_hog_color_features(splits["train"])
    X_val, y_val = extract_hog_color_features(splits["val"])
    feat_time = time.perf_counter() - t0
    print(
        f"[OK] Feature shape: train={X_train.shape}, val={X_val.shape} "
        f"(extracted in {feat_time:.1f}s)"
    )

    baselines = {
        "hog_svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=10.0, probability=True, class_weight="balanced", random_state=seed)),
            ]
        ),
        "hog_rf": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)),
            ]
        ),
    }

    results: Dict[str, Dict[str, object]] = {}
    for name, pipe in baselines.items():
        print(f"\n[INFO] Training classical baseline: {name}...")
        t_start = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_sec = time.perf_counter() - t_start

        val_preds = pipe.predict(X_val)
        val_acc = accuracy_score(y_val, val_preds)
        val_f1_macro = f1_score(y_val, val_preds, average="macro")
        val_f1_weighted = f1_score(y_val, val_preds, average="weighted")

        model_path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(pipe, model_path)

        summary = {
            "model_name": name,
            "val_accuracy": round(float(val_acc), 4),
            "val_macro_f1": round(float(val_f1_macro), 4),
            "val_weighted_f1": round(float(val_f1_weighted), 4),
            "train_time_sec": round(train_sec, 2),
            "feature_dim": int(X_train.shape[1]),
            "val_report": classification_report(
                y_val, val_preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0
            ),
        }
        results[name] = summary
        with open(METRICS_DIR / f"{name}_val.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(
            f"[OK] {name} -> Val Acc: {val_acc * 100:.2f}% | "
            f"Macro-F1: {val_f1_macro:.4f} | Saved: {model_path.name}"
        )

    return results


# ---------------------------------------------------------------------------
# 2. Optimizer / Scheduler Helpers
# ---------------------------------------------------------------------------
def _make_optimizer(model: nn.Module, name: str, lr: float, weight_decay: float):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = name.lower()
    if opt == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if opt == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if opt == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {name}")


def _make_scheduler(optimizer, scheduler_name: str, epochs: int):
    sched = scheduler_name.lower()
    if sched == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    if sched == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(epochs // 3, 1), gamma=0.1)
    return None


# ---------------------------------------------------------------------------
# 3. Single Epoch Train / Validation Loops
# ---------------------------------------------------------------------------
def _train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer,
    device: torch.device,
    mix_mode: str = "none",
    mix_alpha: float = 0.4,
    mix_prob: float = 0.5,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in tqdm(loader, leave=False, desc="  train"):
        images = images.to(device)
        targets = targets.to(device)

        mixed_images, targets_a, targets_b, lam = apply_mixup_cutmix(
            images, targets, mode=mix_mode, alpha=mix_alpha, prob=mix_prob
        )

        optimizer.zero_grad()
        outputs = model(mixed_images)
        if lam < 1.0:
            loss = lam * criterion(outputs, targets_a) + (1.0 - lam) * criterion(outputs, targets_b)
        else:
            loss = criterion(outputs, targets)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        batch_sz = images.size(0)
        running_loss += loss.item() * batch_sz
        preds = outputs.argmax(dim=1)
        if lam < 1.0:
            correct += (
                lam * (preds == targets_a).float().sum().item()
                + (1.0 - lam) * (preds == targets_b).float().sum().item()
            )
        else:
            correct += (preds == targets).sum().item()
        total += batch_sz

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def _validate_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        outputs = model(images)
        loss = criterion(outputs, targets)

        running_loss += loss.item() * images.size(0)
        all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    total = len(all_targets)
    avg_loss = running_loss / max(total, 1)
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return avg_loss, float(acc), float(macro_f1)


# ---------------------------------------------------------------------------
# 4. Training Curve Plot & Overfitting Diagnostics (Assignment Section 11)
# ---------------------------------------------------------------------------
def _plot_training_curves(history: Dict[str, List[float]], save_path: Path, title: str, stage1_end: int = 0) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Loss curve
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss", linewidth=2)
    if 0 < stage1_end < len(epochs):
        axes[0].axvline(stage1_end + 0.5, color="gray", linestyle="--", label="Fine-Tuning Başlangıcı")
    axes[0].set_title(f"{title} — Kayıp (Loss) Eğrisi", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Accuracy curve
    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, [a * 100 for a in history["val_acc"]], label="Validation Accuracy", linewidth=2)
    if 0 < stage1_end < len(epochs):
        axes[1].axvline(stage1_end + 0.5, color="gray", linestyle="--", label="Fine-Tuning Başlangıcı")
    axes[1].set_title(f"{title} — Doğruluk (Accuracy) Eğrisi", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def _diagnose_overfitting(history: Dict[str, List[float]], best_epoch: int) -> Dict[str, object]:
    """Quantify overfitting gap to answer: 'Is the model overfitting? How do you know?'"""
    idx = max(0, best_epoch - 1)
    best_train_acc = history["train_acc"][idx]
    best_val_acc = history["val_acc"][idx]
    final_train_acc = history["train_acc"][-1]
    final_val_acc = history["val_acc"][-1]
    final_gap = final_train_acc - final_val_acc
    loss_divergence = history["val_loss"][-1] - history["train_loss"][-1]

    if final_gap > 0.12 or loss_divergence > 0.4:
        status = "Significant overfitting observed"
    elif final_gap > 0.06 or loss_divergence > 0.2:
        status = "Mild overfitting observed"
    else:
        status = "Well-regularized (no severe overfitting)"

    return {
        "best_epoch": best_epoch,
        "best_train_acc": round(float(best_train_acc), 4),
        "best_val_acc": round(float(best_val_acc), 4),
        "final_train_acc": round(float(final_train_acc), 4),
        "final_val_acc": round(float(final_val_acc), 4),
        "final_acc_gap": round(float(final_gap), 4),
        "final_loss_gap": round(float(loss_divergence), 4),
        "diagnosis": status,
    }


# ---------------------------------------------------------------------------
# 5. Deep Learning Training Entry Point
# ---------------------------------------------------------------------------
def train_model(cfg: TrainConfig, save_checkpoint: bool = True) -> Dict[str, object]:
    """Train a deep learning model using cfg and return history & best validation metrics."""
    ensure_dirs()
    set_seed(cfg.seed)
    device = get_device()

    run_id = f"{cfg.model_name}_{cfg.run_tag}" if cfg.run_tag else cfg.model_name
    print(f"\n{'=' * 65}")
    print(f"[TRAIN] Run: {run_id} | Device: {device} | Seed: {cfg.seed}")
    print(
        f"        epochs={cfg.epochs} | bs={cfg.batch_size} | lr={cfg.lr} | "
        f"opt={cfg.optimizer} | drop={cfg.dropout} | cw={cfg.use_class_weights} | "
        f"aug={cfg.use_augmentation} | mix={cfg.mix_mode}"
    )
    print(f"{'=' * 65}")

    train_loader, val_loader, _, splits = create_dataloaders(
        batch_size=cfg.batch_size,
        use_augmentation=cfg.use_augmentation,
        num_workers=cfg.num_workers,
    )

    model = build_model(
        cfg.model_name,
        num_classes=len(CLASS_NAMES),
        pretrained=cfg.pretrained,
        dropout=cfg.dropout,
    ).to(device)

    total_params, _ = count_parameters(model)
    size_mb = estimate_model_size_mb(model)

    class_weights = compute_class_weights(splits["train"], device) if cfg.use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)

    # Unweighted criterion for unbiased validation loss reporting
    val_criterion = nn.CrossEntropyLoss()

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }

    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    use_two_stage = cfg.two_stage and cfg.model_name != "simple_cnn" and cfg.stage1_epochs > 0
    stage1_end = min(cfg.stage1_epochs, cfg.epochs) if use_two_stage else 0

    # Configure initial stage
    if use_two_stage:
        print(f"[STAGE 1] Frozen backbone head warm-up for {stage1_end} epochs (lr={cfg.stage1_lr})")
        freeze_backbone(model, cfg.model_name)
        optimizer = _make_optimizer(model, cfg.optimizer, cfg.stage1_lr, cfg.weight_decay)
        scheduler = _make_scheduler(optimizer, cfg.scheduler, stage1_end)
    else:
        optimizer = _make_optimizer(model, cfg.optimizer, cfg.lr, cfg.weight_decay)
        scheduler = _make_scheduler(optimizer, cfg.scheduler, cfg.epochs)

    t0 = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        # Switch from Stage 1 -> Stage 2
        if use_two_stage and epoch == stage1_end + 1:
            remaining = cfg.epochs - stage1_end
            print(f"[STAGE 2] Unfreezing final blocks for fine-tuning ({remaining} epochs, lr={cfg.lr})")
            unfreeze_last_blocks(model, cfg.model_name)
            optimizer = _make_optimizer(model, cfg.optimizer, cfg.lr, cfg.weight_decay)
            scheduler = _make_scheduler(optimizer, cfg.scheduler, remaining)
            epochs_no_improve = 0

        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = _train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            mix_mode=cfg.mix_mode,
            mix_alpha=cfg.mix_alpha,
            mix_prob=cfg.mix_prob,
        )
        val_loss, val_acc, val_macro_f1 = _validate_one_epoch(model, val_loader, val_criterion, device)

        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["val_macro_f1"].append(round(val_macro_f1, 5))
        history["lr"].append(current_lr)

        print(
            f"  Epoch {epoch:02d}/{cfg.epochs:02d} | LR {current_lr:.2e} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc * 100:.2f}% | "
            f"Val Loss {val_loss:.4f} Acc {val_acc * 100:.2f}% Macro-F1 {val_macro_f1:.4f}"
        )

        # Select best model strictly by validation Macro-F1 (tie-break: val_loss)
        improved = (val_macro_f1 > best_val_f1 + 1e-4) or (
            abs(val_macro_f1 - best_val_f1) <= 1e-4 and val_loss < best_val_loss
        )
        if improved:
            best_val_f1 = val_macro_f1
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        # Allow early stopping only after Stage 1 warm-up completes
        if epoch > stage1_end and epochs_no_improve >= cfg.early_stopping_patience:
            print(f"[EARLY STOP] No validation Macro-F1 improvement for {cfg.early_stopping_patience} epochs.")
            break

    train_duration = time.perf_counter() - t0
    overfit_info = _diagnose_overfitting(history, best_epoch)

    # Save best checkpoint
    ckpt_path = MODELS_DIR / f"{run_id}.pt"
    if save_checkpoint:
        torch.save(
            {
                "run_id": run_id,
                "model_name": cfg.model_name,
                "config": asdict(cfg),
                "class_names": CLASS_NAMES,
                "best_epoch": best_epoch,
                "best_val_acc": best_val_acc,
                "best_val_macro_f1": best_val_f1,
                "best_val_loss": best_val_loss,
                "state_dict": best_weights,
            },
            ckpt_path,
        )
        print(f"[OK] Saved best checkpoint -> {ckpt_path}")

    # Plot training curves
    curve_path = PLOTS_DIR / f"training_curves_{run_id}.png"
    _plot_training_curves(history, curve_path, title=run_id, stage1_end=stage1_end)

    result = {
        "run_id": run_id,
        "model_name": cfg.model_name,
        "config": asdict(cfg),
        "total_params": int(total_params),
        "model_size_mb": size_mb,
        "best_epoch": int(best_epoch),
        "best_val_acc": round(float(best_val_acc), 4),
        "best_val_macro_f1": round(float(best_val_f1), 4),
        "best_val_loss": round(float(best_val_loss), 4),
        "train_time_sec": round(train_duration, 2),
        "overfitting_analysis": overfit_info,
        "history": history,
        "checkpoint_path": str(ckpt_path) if save_checkpoint else "",
    }
    with open(METRICS_DIR / f"{run_id}_train.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(
        f"[DONE] {run_id} | Best Epoch {best_epoch} | "
        f"Best Val Acc: {best_val_acc * 100:.2f}% | Best Macro-F1: {best_val_f1:.4f} | "
        f"Time: {train_duration:.1f}s | {overfit_info['diagnosis']}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TrashNet baselines or DL models.")
    parser.add_argument(
        "--model",
        type=str,
        default="resnet50",
        choices=SUPPORTED_MODELS + ["classical"],
        help="Model to train (or 'classical' for HOG+SVM & Random Forest).",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--stage1-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--stage1-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "adam", "sgd"])
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "step", "none"])
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--mix-mode", type=str, default="none", choices=["none", "mixup", "cutmix"])
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--no-two-stage", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    if args.model == "classical":
        train_classical_baselines(seed=args.seed)
        return

    cfg = TrainConfig(
        model_name=args.model,
        epochs=args.epochs,
        stage1_epochs=args.stage1_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        stage1_lr=args.stage1_lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        dropout=args.dropout,
        use_class_weights=not args.no_class_weights,
        use_augmentation=not args.no_aug,
        mix_mode=args.mix_mode,
        two_stage=not args.no_two_stage,
        pretrained=not args.no_pretrained,
        early_stopping_patience=args.patience,
        seed=args.seed,
        run_tag=args.tag,
    )
    train_model(cfg)


if __name__ == "__main__":
    main()
