"""Exploratory Data Analysis (EDA) for TrashNet (Assignment Section 5).

Generates and saves:
  - results/eda/class_distribution.png     : Overall + Train/Val/Test counts
  - results/eda/sample_images.png          : Sample images grid per class
  - results/eda/rgb_histograms.png         : Per-class mean RGB intensity histograms
  - results/eda/image_stats.png            : Image resolution / aspect ratio / brightness
  - results/eda/pixel_correlation.png      : RGB channel & brightness correlation matrix
  - results/eda/eda_summary.json           : Quantitative dataset summary
"""

from __future__ import annotations

import json
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns

from src.config import CLASS_LABELS_TR, CLASS_NAMES, EDA_DIR, ensure_dirs
from src.preprocessing import load_splits


def _plot_class_distribution(splits: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    full_df = pd.concat(splits.values(), ignore_index=True)
    counts_total = full_df["class_name"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    counts_train = splits["train"]["class_name"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    counts_val = splits["val"]["class_name"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    counts_test = splits["test"]["class_name"].value_counts().reindex(CLASS_NAMES, fill_value=0)

    labels = [f"{c}\n({CLASS_LABELS_TR[c]})" for c in CLASS_NAMES]
    x = np.arange(len(CLASS_NAMES))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Overall bar chart with percentages
    colors = sns.color_palette("Set2", len(CLASS_NAMES))
    bars = axes[0].bar(x, counts_total.values, color=colors, edgecolor="#333333")
    axes[0].set_title("TrashNet Sınıf Dağılımı (Toplam Görsel)", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Görsel Sayısı")
    total_n = len(full_df)
    for bar, cnt in zip(bars, counts_total.values):
        pct = 100.0 * cnt / max(total_n, 1)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            f"{cnt}\n(%{pct:.1f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[0].set_ylim(0, max(counts_total.values) * 1.18)

    # Right: Train / Val / Test stratified split breakdown
    axes[1].bar(x - width, counts_train.values, width, label=f"Train ({len(splits['train'])})", color="#4C72B0")
    axes[1].bar(x, counts_val.values, width, label=f"Val ({len(splits['val'])})", color="#55A868")
    axes[1].bar(x + width, counts_test.values, width, label=f"Test ({len(splits['test'])})", color="#C44E52")
    axes[1].set_title("Stratified Bölümleme (%70 / %15 / %15)", fontsize=12, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Görsel Sayısı")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(EDA_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    return {
        "total_images": int(total_n),
        "split_sizes": {k: int(len(v)) for k, v in splits.items()},
        "class_counts": {c: int(counts_total[c]) for c in CLASS_NAMES},
        "class_percentages": {c: round(100.0 * counts_total[c] / max(total_n, 1), 2) for c in CLASS_NAMES},
        "imbalance_ratio_max_to_min": round(
            float(counts_total.max() / max(counts_total.min(), 1)), 2
        ),
    }


def _plot_sample_images(train_df: pd.DataFrame, samples_per_class: int = 5) -> None:
    fig, axes = plt.subplots(
        len(CLASS_NAMES), samples_per_class, figsize=(samples_per_class * 2.4, len(CLASS_NAMES) * 2.2)
    )
    for row_idx, cls in enumerate(CLASS_NAMES):
        cls_paths = train_df[train_df["class_name"] == cls]["path"].head(samples_per_class).tolist()
        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx]
            if col_idx < len(cls_paths):
                with Image.open(cls_paths[col_idx]) as img:
                    ax.imshow(img.convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(
                    f"{cls}\n({CLASS_LABELS_TR[cls]})",
                    fontsize=10,
                    fontweight="bold",
                    rotation=0,
                    labelpad=48,
                    va="center",
                )
    fig.suptitle("TrashNet Örnek Görseller (Her Sınıftan 5 Eğitim Örneği)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0.06, 0, 1, 0.97])
    plt.savefig(EDA_DIR / "sample_images.png", dpi=150)
    plt.close(fig)


def _compute_image_stats_and_histograms(full_df: pd.DataFrame) -> Dict[str, object]:
    stats_rows: List[Dict[str, object]] = []
    class_hists = {c: np.zeros((3, 32), dtype=np.float64) for c in CLASS_NAMES}
    class_counts = {c: 0 for c in CLASS_NAMES}

    for _, row in full_df.iterrows():
        cls = row["class_name"]
        with Image.open(row["path"]) as img:
            w, h = img.size
            rgb = img.convert("RGB")
            arr = np.asarray(rgb.resize((128, 128)), dtype=np.float32) / 255.0

        r_mean, g_mean, b_mean = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
        r_std, g_std, b_std = arr[:, :, 0].std(), arr[:, :, 1].std(), arr[:, :, 2].std()
        brightness = arr.mean()

        stats_rows.append(
            {
                "class_name": cls,
                "width": w,
                "height": h,
                "aspect_ratio": w / max(h, 1),
                "r_mean": r_mean,
                "g_mean": g_mean,
                "b_mean": b_mean,
                "r_std": r_std,
                "g_std": g_std,
                "b_std": b_std,
                "brightness": brightness,
            }
        )

        for ch in range(3):
            hist, _ = np.histogram(arr[:, :, ch], bins=32, range=(0.0, 1.0), density=True)
            class_hists[cls][ch] += hist
        class_counts[cls] += 1

    stats_df = pd.DataFrame(stats_rows)

    # RGB Histograms per class
    bins = np.linspace(0, 1, 32)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, cls in zip(axes.flat, CLASS_NAMES):
        denom = max(class_counts[cls], 1)
        ax.plot(bins, class_hists[cls][0] / denom, color="red", label="R", linewidth=1.8)
        ax.plot(bins, class_hists[cls][1] / denom, color="green", label="G", linewidth=1.8)
        ax.plot(bins, class_hists[cls][2] / denom, color="blue", label="B", linewidth=1.8)
        ax.set_title(f"{cls} ({CLASS_LABELS_TR[cls]})", fontweight="bold")
        ax.set_xlabel("Normalize Piksel Değeri [0, 1]")
        ax.set_ylabel("Yoğunluk")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle("Sınıflara Göre Ortalama RGB Renk Histogramları", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(EDA_DIR / "rgb_histograms.png", dpi=150)
    plt.close(fig)

    # Resolution & brightness distributions
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.boxplot(data=stats_df, x="class_name", y="brightness", order=CLASS_NAMES, palette="Set2", ax=axes[0])
    axes[0].set_title("Sınıf Bazlı Ortalama Parlaklık Dağılımı", fontweight="bold")
    axes[0].set_xlabel("Sınıf")
    axes[0].set_ylabel("Ortalama Parlaklık [0, 1]")

    sns.boxplot(
        data=stats_df,
        x="class_name",
        y="r_std",
        order=CLASS_NAMES,
        palette="Set3",
        ax=axes[1],
    )
    axes[1].set_title("Sınıf Bazlı Kırmızı Kanal Kontrast (Std)", fontweight="bold")
    axes[1].set_xlabel("Sınıf")
    axes[1].set_ylabel("Standart Sapma")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "image_stats.png", dpi=150)
    plt.close(fig)

    # Correlation matrix of color/contrast features
    corr_cols = ["r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std", "brightness"]
    corr = stats_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Görüntü Renk ve Kontrast Öznitelikleri Korelasyon Matrisi", fontweight="bold")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "pixel_correlation.png", dpi=150)
    plt.close(fig)

    res_counts = stats_df.apply(lambda r: f"{int(r['width'])}x{int(r['height'])}", axis=1).value_counts()
    return {
        "unique_resolutions": {k: int(v) for k, v in res_counts.head(5).items()},
        "overall_rgb_mean": [
            round(float(stats_df["r_mean"].mean()), 4),
            round(float(stats_df["g_mean"].mean()), 4),
            round(float(stats_df["b_mean"].mean()), 4),
        ],
        "overall_rgb_std": [
            round(float(stats_df["r_std"].mean()), 4),
            round(float(stats_df["g_std"].mean()), 4),
            round(float(stats_df["b_std"].mean()), 4),
        ],
    }


def run_eda() -> Dict[str, object]:
    """Run full EDA and save all plots and summary JSON to results/eda/."""
    ensure_dirs()
    splits = load_splits()
    full_df = pd.concat(splits.values(), ignore_index=True)

    print("[INFO] Running Exploratory Data Analysis (EDA)...")
    dist_summary = _plot_class_distribution(splits)
    _plot_sample_images(splits["train"])
    img_summary = _compute_image_stats_and_histograms(full_df)

    summary = {**dist_summary, **img_summary}
    out_path = EDA_DIR / "eda_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[OK] EDA visualizations and summary saved to: {EDA_DIR}")
    return summary


def main() -> None:
    run_eda()


if __name__ == "__main__":
    main()
