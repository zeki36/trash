"""Final test-set evaluation, comparison matrix, and mandatory Error Analysis.

Implements Assignment Sections 10, 13, and 14:
  - Accuracy, Macro & Weighted Precision, Recall, F1-score, per-class metrics
  - Confusion Matrix (raw counts + normalized heatmap)
  - Multi-class ROC-AUC (OvR) and PR-AUC (Average Precision) curves
  - Inference latency / FPS / parameter count / model size (Accuracy-Latency Matrix)
  - Mandatory Error Analysis: >=5 correctly classified & >=5 incorrectly classified
    test samples with confidence, top-3 probabilities, and Grad-CAM overlays
  - Unified model comparison table (results/metrics/model_comparison.csv)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
import torch
import torch.nn.functional as F

from src.config import (
    CLASS_LABELS_TR,
    CLASS_NAMES,
    ERRORS_DIR,
    GRADCAM_DIR,
    IMAGE_SIZE,
    METRICS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    ensure_dirs,
    get_device,
)
from src.explain import GradCAM, overlay_cam
from src.model import (
    benchmark_latency,
    build_model,
    count_parameters,
    estimate_model_size_mb,
)
from src.preprocessing import (
    create_dataloaders,
    denormalize,
    extract_hog_color_features,
    get_transforms,
    load_splits,
)


# ---------------------------------------------------------------------------
# Plot Helpers
# ---------------------------------------------------------------------------
def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    labels = [f"{c}\n({CLASS_LABELS_TR[c]})" for c in CLASS_NAMES]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_title(f"{title} — Karmaşıklık Matrisi (Adet)", fontweight="bold")
    axes[0].set_xlabel("Tahmin Edilen Sınıf")
    axes[0].set_ylabel("Gerçek Sınıf")

    sns.heatmap(
        cm_norm * 100,
        annot=True,
        fmt=".1f",
        cmap="Greens",
        xticklabels=labels,
        yticklabels=labels,
        ax=axes[1],
    )
    axes[1].set_title(f"{title} — Normalize Karmaşıklık Matrisi (%)", fontweight="bold")
    axes[1].set_xlabel("Tahmin Edilen Sınıf")
    axes[1].set_ylabel("Gerçek Sınıf")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def _plot_roc_pr_curves(y_true: np.ndarray, y_probs: np.ndarray, save_path: Path, title: str) -> Dict[str, float]:
    n_classes = len(CLASS_NAMES)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    roc_aucs = []
    pr_aucs = []

    for i, cls in enumerate(CLASS_NAMES):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        auc_val = roc_auc_score(y_bin[:, i], y_probs[:, i])
        roc_aucs.append(auc_val)
        axes[0].plot(fpr, tpr, linewidth=1.8, label=f"{cls} (AUC={auc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_bin[:, i], y_probs[:, i])
        ap_val = average_precision_score(y_bin[:, i], y_probs[:, i])
        pr_aucs.append(ap_val)
        axes[1].plot(rec, prec, linewidth=1.8, label=f"{cls} (AP={ap_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title(f"{title} — ROC Eğrileri (OvR)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(alpha=0.25)

    axes[1].set_title(f"{title} — Precision-Recall Eğrileri", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8.5, loc="lower left")
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

    return {
        "roc_auc_macro": round(float(np.mean(roc_aucs)), 4) if roc_aucs else 0.0,
        "pr_auc_macro": round(float(np.mean(pr_aucs)), 4) if pr_aucs else 0.0,
    }


def _generate_error_analysis(
    model: torch.nn.Module,
    model_name: str,
    run_id: str,
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    device: torch.device,
    n_samples: int = 6,
) -> Dict[str, object]:
    """Save >=5 correctly classified and >=5 incorrectly classified test samples + Grad-CAM."""
    correct_idxs = np.where(y_true == y_pred)[0]
    wrong_idxs = np.where(y_true != y_pred)[0]

    # Pick diverse correct samples (high confidence) and highest-confidence mistakes (most informative!)
    correct_sorted = correct_idxs[np.argsort(-y_probs[correct_idxs, y_pred[correct_idxs]])]
    chosen_correct: List[int] = []
    seen_classes = set()
    for idx in correct_sorted:
        c = int(y_true[idx])
        if c not in seen_classes:
            chosen_correct.append(int(idx))
            seen_classes.add(c)
        if len(chosen_correct) >= n_samples:
            break
    for idx in correct_sorted:
        if len(chosen_correct) >= n_samples:
            break
        if int(idx) not in chosen_correct:
            chosen_correct.append(int(idx))

    wrong_sorted = wrong_idxs[np.argsort(-y_probs[wrong_idxs, y_pred[wrong_idxs]])]
    chosen_wrong = [int(i) for i in wrong_sorted[:n_samples]]

    supports_gradcam = model_name.lower() != "vit_b_16"
    cam_engine: Optional[GradCAM] = GradCAM(model, model_name) if supports_gradcam else None
    _, eval_tf = get_transforms(image_size=IMAGE_SIZE, use_augmentation=False)

    def _save_grid(indices: List[int], out_name: str, heading: str) -> List[Dict[str, object]]:
        records: List[Dict[str, object]] = []
        if not indices:
            return records

        cols = min(3, len(indices))
        rows = int(np.ceil(len(indices) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 3.8))
        axes_arr = np.atleast_1d(axes).flatten()

        for ax, idx in zip(axes_arr, indices):
            img_path = test_df.iloc[idx]["path"]
            true_cls = CLASS_NAMES[int(y_true[idx])]
            pred_cls = CLASS_NAMES[int(y_pred[idx])]
            conf = float(y_probs[idx, y_pred[idx]])
            top3 = np.argsort(-y_probs[idx])[:3]
            top3_str = ", ".join([f"{CLASS_NAMES[t]}:{y_probs[idx, t]*100:.1f}%" for t in top3])

            with Image.open(img_path) as pil_img:
                rgb_pil = pil_img.convert("RGB")
                tensor = eval_tf(rgb_pil).unsqueeze(0).to(device)
                rgb_np = denormalize(tensor[0])

            if cam_engine is not None:
                cam, _, _ = cam_engine.generate(tensor, target_class=int(y_pred[idx]))
                vis = overlay_cam(rgb_np, cam, alpha=0.45)
            else:
                vis = rgb_np

            ax.imshow(vis)
            color = "#1b7a3d" if true_cls == pred_cls else "#b82525"
            ax.set_title(
                f"Gerçek: {true_cls} | Tahmin: {pred_cls} ({conf*100:.1f}%)\n{Path(img_path).name}",
                fontsize=9.5,
                fontweight="bold",
                color=color,
            )
            ax.set_xticks([])
            ax.set_yticks([])

            records.append(
                {
                    "image": str(img_path),
                    "true_class": true_cls,
                    "predicted_class": pred_cls,
                    "confidence": round(conf, 4),
                    "top3": top3_str,
                }
            )

        for ax in axes_arr[len(indices) :]:
            ax.axis("off")

        fig.suptitle(heading, fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(ERRORS_DIR / out_name, dpi=150)
        plt.close(fig)
        return records

    correct_records = _save_grid(
        chosen_correct,
        f"{run_id}_correct_examples.png",
        f"{run_id} — Doğru Sınıflandırılan Örnekler" + (" (Grad-CAM)" if cam_engine else ""),
    )
    wrong_records = _save_grid(
        chosen_wrong,
        f"{run_id}_incorrect_examples.png",
        f"{run_id} — Hatalı Sınıflandırılan Örnekler" + (" (Grad-CAM)" if cam_engine else ""),
    )

    if cam_engine is not None:
        # Also save a side-by-side Original vs Grad-CAM explainability figure
        fig, axes = plt.subplots(2, min(4, len(chosen_correct)), figsize=(13, 6.2))
        n_show = min(4, len(chosen_correct))
        for col in range(n_show):
            idx = chosen_correct[col]
            img_path = test_df.iloc[idx]["path"]
            with Image.open(img_path) as pil_img:
                tensor = eval_tf(pil_img.convert("RGB")).unsqueeze(0).to(device)
                rgb_np = denormalize(tensor[0])
            cam, _, conf = cam_engine.generate(tensor, target_class=int(y_pred[idx]))
            axes[0, col].imshow(rgb_np)
            axes[0, col].set_title(f"{CLASS_NAMES[int(y_true[idx])]} (Orijinal)", fontsize=9.5)
            axes[0, col].axis("off")
            axes[1, col].imshow(overlay_cam(rgb_np, cam, alpha=0.45))
            axes[1, col].set_title(f"Grad-CAM ({conf*100:.1f}%)", fontsize=9.5)
            axes[1, col].axis("off")
        fig.suptitle(f"{run_id} — Açıklanabilir Yapay Zeka (Grad-CAM)", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(GRADCAM_DIR / f"{run_id}_gradcam_showcase.png", dpi=150)
        plt.close(fig)
        cam_engine.close()

    # Most confused pairs
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    np.fill_diagonal(cm, 0)
    pairs = []
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            if cm[i, j] > 0:
                pairs.append(
                    {
                        "true_class": CLASS_NAMES[i],
                        "predicted_class": CLASS_NAMES[j],
                        "count": int(cm[i, j]),
                    }
                )
    pairs.sort(key=lambda d: -d["count"])

    error_report = {
        "run_id": run_id,
        "total_test_samples": int(len(y_true)),
        "total_correct": int(len(correct_idxs)),
        "total_incorrect": int(len(wrong_idxs)),
        "top_confused_pairs": pairs[:8],
        "correct_examples": correct_records,
        "incorrect_examples": wrong_records,
    }
    with open(ERRORS_DIR / f"{run_id}_error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(error_report, f, indent=2, ensure_ascii=False)
    return error_report


# ---------------------------------------------------------------------------
# Public Evaluators
# ---------------------------------------------------------------------------
def evaluate_checkpoint(checkpoint_path: Path, run_error_analysis: bool = True) -> Dict[str, object]:
    """Evaluate a saved PyTorch checkpoint strictly on the isolated test split."""
    ensure_dirs()
    device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    run_id = ckpt.get("run_id", checkpoint_path.stem)
    dropout = float(ckpt.get("config", {}).get("dropout", 0.3))

    model = build_model(model_name, num_classes=len(CLASS_NAMES), pretrained=False, dropout=dropout).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    _, _, test_loader, splits = create_dataloaders(batch_size=32, use_augmentation=False, num_workers=0)
    all_probs: List[np.ndarray] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            probs = F.softmax(model(images), dim=1).cpu().numpy()
            all_probs.append(probs)
            all_targets.extend(targets.tolist())

    y_probs = np.vstack(all_probs)
    y_true = np.array(all_targets, dtype=int)
    y_pred = y_probs.argmax(axis=1)

    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)

    _plot_confusion_matrix(y_true, y_pred, PLOTS_DIR / f"confusion_matrix_{run_id}.png", title=run_id)
    auc_scores = _plot_roc_pr_curves(y_true, y_probs, PLOTS_DIR / f"roc_pr_{run_id}.png", title=run_id)

    total_params, _ = count_parameters(model)
    size_mb = estimate_model_size_mb(model)
    latency = benchmark_latency(model, device=device, image_size=IMAGE_SIZE, warmup=5, runs=30)

    if run_error_analysis:
        _generate_error_analysis(
            model, model_name, run_id, splits["test"], y_true, y_pred, y_probs, device=device
        )

    metrics = {
        "run_id": run_id,
        "model_name": model_name,
        "test_accuracy": round(float(acc), 4),
        "macro_precision": round(float(report["macro avg"]["precision"]), 4),
        "macro_recall": round(float(report["macro avg"]["recall"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "roc_auc_macro": auc_scores["roc_auc_macro"],
        "pr_auc_macro": auc_scores["pr_auc_macro"],
        "total_params": int(total_params),
        "model_size_mb": size_mb,
        **latency,
        "per_class_f1": {c: round(float(report[c]["f1-score"]), 4) for c in CLASS_NAMES},
        "classification_report": report,
    }
    with open(METRICS_DIR / f"{run_id}_test.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(
        f"[TEST] {run_id:<24} | Acc {acc*100:5.2f}% | Macro-F1 {metrics['macro_f1']:.4f} | "
        f"ROC-AUC {metrics['roc_auc_macro']:.4f} | Latency {latency['latency_ms_mean']:.1f} ms "
        f"({latency['fps']:.0f} FPS) | Trash-F1 {metrics['per_class_f1']['trash']:.3f}"
    )
    return metrics


def evaluate_classical_baseline(joblib_path: Path) -> Dict[str, object]:
    """Evaluate a saved HOG+Color Histogram classical ML baseline on the isolated test split."""
    ensure_dirs()
    name = joblib_path.stem
    pipe = joblib.load(joblib_path)
    splits = load_splits()
    X_test, y_true = extract_hog_color_features(splits["test"])
    y_probs = pipe.predict_proba(X_test)
    y_pred = y_probs.argmax(axis=1)

    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)

    _plot_confusion_matrix(y_true, y_pred, PLOTS_DIR / f"confusion_matrix_{name}.png", title=name)
    auc_scores = _plot_roc_pr_curves(y_true, y_probs, PLOTS_DIR / f"roc_pr_{name}.png", title=name)

    metrics = {
        "run_id": name,
        "model_name": name,
        "test_accuracy": round(float(acc), 4),
        "macro_precision": round(float(report["macro avg"]["precision"]), 4),
        "macro_recall": round(float(report["macro avg"]["recall"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "roc_auc_macro": auc_scores["roc_auc_macro"],
        "pr_auc_macro": auc_scores["pr_auc_macro"],
        "total_params": 0,
        "model_size_mb": round(joblib_path.stat().st_size / (1024 ** 2), 2),
        "latency_ms_mean": None,
        "latency_ms_std": None,
        "fps": None,
        "per_class_f1": {c: round(float(report[c]["f1-score"]), 4) for c in CLASS_NAMES},
        "classification_report": report,
    }
    with open(METRICS_DIR / f"{name}_test.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(
        f"[TEST] {name:<24} | Acc {acc*100:5.2f}% | Macro-F1 {metrics['macro_f1']:.4f} | "
        f"Trash-F1 {metrics['per_class_f1']['trash']:.3f}"
    )
    return metrics


def build_comparison_table() -> pd.DataFrame:
    """Aggregate all *_test.json metrics into a comparison CSV + Accuracy-vs-Latency plot."""
    rows = []
    for jf in sorted(METRICS_DIR.glob("*_test.json")):
        with open(jf, "r", encoding="utf-8") as f:
            m = json.load(f)
        rows.append(
            {
                "run_id": m["run_id"],
                "model_name": m["model_name"],
                "test_accuracy": m["test_accuracy"],
                "macro_precision": m["macro_precision"],
                "macro_recall": m["macro_recall"],
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
                "roc_auc_macro": m["roc_auc_macro"],
                "pr_auc_macro": m["pr_auc_macro"],
                "trash_f1": m["per_class_f1"]["trash"],
                "plastic_f1": m["per_class_f1"]["plastic"],
                "glass_f1": m["per_class_f1"]["glass"],
                "paper_f1": m["per_class_f1"]["paper"],
                "cardboard_f1": m["per_class_f1"]["cardboard"],
                "metal_f1": m["per_class_f1"]["metal"],
                "total_params": m.get("total_params", 0),
                "model_size_mb": m.get("model_size_mb", 0),
                "latency_ms": m.get("latency_ms_mean"),
                "fps": m.get("fps"),
            }
        )

    if not rows:
        print("[WARN] No *_test.json files found in results/metrics/.")
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("test_accuracy", ascending=False).reset_index(drop=True)
    out_csv = METRICS_DIR / "model_comparison.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[OK] Saved model comparison table -> {out_csv}")

    # Plot Accuracy comparison bar chart
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(df))
    ax.bar(x - 0.18, df["test_accuracy"] * 100, width=0.36, label="Test Accuracy (%)", color="#4C72B0")
    ax.bar(x + 0.18, df["macro_f1"] * 100, width=0.36, label="Macro-F1 (%)", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(df["run_id"], rotation=25, ha="right")
    ax.set_ylabel("Skor (%)")
    ax.set_title("Model Karşılaştırması: Test Doğruluğu vs Macro-F1", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_comparison_bar.png", dpi=150)
    plt.close(fig)

    # Accuracy-vs-Latency scatter plot (for IoT / Smart Recycling analysis)
    dl_df = df.dropna(subset=["latency_ms"])
    if len(dl_df) >= 2:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        sizes = np.clip(dl_df["model_size_mb"].fillna(10) * 8, 80, 900)
        scatter = ax.scatter(
            dl_df["latency_ms"],
            dl_df["test_accuracy"] * 100,
            s=sizes,
            alpha=0.75,
            c=dl_df["macro_f1"],
            cmap="viridis",
            edgecolors="#222222",
        )
        for _, r in dl_df.iterrows():
            ax.annotate(
                f"{r['run_id']}\n({r['model_size_mb']:.1f} MB)",
                (r["latency_ms"], r["test_accuracy"] * 100),
                textcoords="offset points",
                xytext=(8, 6),
                fontsize=8.5,
            )
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label("Macro-F1")
        ax.set_xlabel("Tek Görsel Çıkarım Gecikmesi (ms) — Düşük Daha İyi")
        ax.set_ylabel("Test Doğruluğu (%)")
        ax.set_title("Doğruluk–Gecikme (Accuracy vs Latency) Matrisi", fontweight="bold")
        ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "accuracy_vs_latency.png", dpi=150)
        plt.close(fig)

    return df


def evaluate_all() -> pd.DataFrame:
    """Evaluate every saved checkpoint & classical baseline in models/."""
    ensure_dirs()
    for jp in sorted(MODELS_DIR.glob("*.joblib")):
        evaluate_classical_baseline(jp)
    for cp in sorted(MODELS_DIR.glob("*.pt")):
        evaluate_checkpoint(cp, run_error_analysis=True)
    return build_comparison_table()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TrashNet models on isolated test split.")
    parser.add_argument("--checkpoint", type=str, default="", help="Path to a specific .pt checkpoint.")
    parser.add_argument("--all", action="store_true", help="Evaluate all models in models/.")
    parser.add_argument("--no-errors", action="store_true", help="Skip error analysis image grids.")
    args = parser.parse_args()

    if args.all or not args.checkpoint:
        df = evaluate_all()
        if not df.empty:
            print("\n=== TEST SET COMPARISON SUMMARY ===")
            print(df[["run_id", "test_accuracy", "macro_f1", "trash_f1", "model_size_mb", "latency_ms"]].to_string(index=False))
    else:
        evaluate_checkpoint(Path(args.checkpoint), run_error_analysis=not args.no_errors)
        build_comparison_table()


if __name__ == "__main__":
    main()
