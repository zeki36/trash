"""Controlled Experimental Study (Section 9) & Ablation Study (Section 12).

All comparisons are performed strictly on the VALIDATION split so the test set
remains completely untouched during hyperparameter tuning and component selection.

Outputs:
  - results/metrics/experimental_study.csv & results/plots/experimental_study.png
  - results/metrics/ablation_study.csv     & results/plots/ablation_study.png
"""

from __future__ import annotations

import argparse
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import METRICS_DIR, PLOTS_DIR, RANDOM_SEED, TrainConfig, ensure_dirs
from src.train import train_model


def _plot_bar_results(df: pd.DataFrame, x_col: str, title: str, save_path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5))
    x = np.arange(len(df))
    w = 0.36
    ax.bar(x - w / 2, df["val_acc"] * 100, width=w, label="Validation Accuracy (%)", color="#4C72B0")
    ax.bar(x + w / 2, df["val_macro_f1"] * 100, width=w, label="Validation Macro-F1 (%)", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(df[x_col], rotation=22, ha="right", fontsize=9)
    ax.set_ylabel("Skor (%)")
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def run_experimental_study(
    model_name: str = "resnet50",
    epochs: int = 12,
    stage1_epochs: int = 4,
    batch_size: int = 32,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Investigate >=3 controlled experimental factors (Assignment Section 9).

    Factors investigated (5 factors total):
      1. Learning rate (1e-3 vs 1e-4 vs 3e-5)
      2. Dropout (0.0 vs 0.3 vs 0.5)
      3. Optimizer (AdamW vs SGD)
      4. Advanced Augmentation (none vs Mixup vs CutMix)
      5. Batch size (16 vs 32)
    """
    ensure_dirs()
    experiments: List[Dict[str, object]] = [
        {"exp_name": "exp_ref_lr1e-4_drop0.3_adamw", "factor": "Reference", "lr": 1e-4, "dropout": 0.3, "optimizer": "adamw", "mix_mode": "none", "batch_size": batch_size},
        # Factor 1: Learning rate
        {"exp_name": "exp_lr_1e-3", "factor": "Learning Rate", "lr": 1e-3, "dropout": 0.3, "optimizer": "adamw", "mix_mode": "none", "batch_size": batch_size},
        {"exp_name": "exp_lr_3e-5", "factor": "Learning Rate", "lr": 3e-5, "dropout": 0.3, "optimizer": "adamw", "mix_mode": "none", "batch_size": batch_size},
        # Factor 2: Dropout
        {"exp_name": "exp_dropout_0.0", "factor": "Dropout", "lr": 1e-4, "dropout": 0.0, "optimizer": "adamw", "mix_mode": "none", "batch_size": batch_size},
        {"exp_name": "exp_dropout_0.5", "factor": "Dropout", "lr": 1e-4, "dropout": 0.5, "optimizer": "adamw", "mix_mode": "none", "batch_size": batch_size},
        # Factor 3: Optimizer
        {"exp_name": "exp_opt_sgd", "factor": "Optimizer", "lr": 1e-3, "dropout": 0.3, "optimizer": "sgd", "mix_mode": "none", "batch_size": batch_size},
        # Factor 4: Mixup / CutMix (Progress Report Future Work)
        {"exp_name": "exp_mixup", "factor": "Mixup/CutMix", "lr": 1e-4, "dropout": 0.3, "optimizer": "adamw", "mix_mode": "mixup", "batch_size": batch_size},
        {"exp_name": "exp_cutmix", "factor": "Mixup/CutMix", "lr": 1e-4, "dropout": 0.3, "optimizer": "adamw", "mix_mode": "cutmix", "batch_size": batch_size},
        # Factor 5: Batch Size
        {"exp_name": "exp_bs_16", "factor": "Batch Size", "lr": 1e-4, "dropout": 0.3, "optimizer": "adamw", "mix_mode": "none", "batch_size": 16},
    ]

    rows = []
    for e in experiments:
        cfg = TrainConfig(
            model_name=model_name,
            epochs=epochs,
            stage1_epochs=stage1_epochs,
            batch_size=int(e["batch_size"]),
            lr=float(e["lr"]),
            dropout=float(e["dropout"]),
            optimizer=str(e["optimizer"]),
            mix_mode=str(e["mix_mode"]),
            use_class_weights=True,
            use_augmentation=True,
            two_stage=True,
            seed=seed,
            run_tag=str(e["exp_name"]),
        )
        res = train_model(cfg, save_checkpoint=False)
        rows.append(
            {
                "exp_name": e["exp_name"],
                "factor": e["factor"],
                "lr": e["lr"],
                "dropout": e["dropout"],
                "optimizer": e["optimizer"],
                "mix_mode": e["mix_mode"],
                "batch_size": e["batch_size"],
                "best_epoch": res["best_epoch"],
                "val_acc": res["best_val_acc"],
                "val_macro_f1": res["best_val_macro_f1"],
                "val_loss": res["best_val_loss"],
                "overfit_gap": res["overfitting_analysis"]["final_acc_gap"],
                "train_time_sec": res["train_time_sec"],
            }
        )

    df = pd.DataFrame(rows)
    out_csv = METRICS_DIR / "experimental_study.csv"
    df.to_csv(out_csv, index=False)
    _plot_bar_results(
        df,
        "exp_name",
        f"Kontrollü Deneysel Çalışma ({model_name} — Doğrulama Seti)",
        PLOTS_DIR / "experimental_study.png",
    )
    print(f"\n[OK] Experimental study saved -> {out_csv}")
    return df


def run_ablation_study(
    model_name: str = "resnet50",
    epochs: int = 12,
    stage1_epochs: int = 4,
    batch_size: int = 32,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Remove/modify one component at a time to quantify each component's contribution."""
    ensure_dirs()
    ablations: List[Dict[str, object]] = [
        {
            "variant": "Full Model (All Components)",
            "use_class_weights": True,
            "use_augmentation": True,
            "dropout": 0.3,
            "two_stage": True,
            "mix_mode": "cutmix",
        },
        {
            "variant": "w/o CutMix",
            "use_class_weights": True,
            "use_augmentation": True,
            "dropout": 0.3,
            "two_stage": True,
            "mix_mode": "none",
        },
        {
            "variant": "w/o Class Weights",
            "use_class_weights": False,
            "use_augmentation": True,
            "dropout": 0.3,
            "two_stage": True,
            "mix_mode": "none",
        },
        {
            "variant": "w/o Data Augmentation",
            "use_class_weights": True,
            "use_augmentation": False,
            "dropout": 0.3,
            "two_stage": True,
            "mix_mode": "none",
        },
        {
            "variant": "w/o Dropout",
            "use_class_weights": True,
            "use_augmentation": True,
            "dropout": 0.0,
            "two_stage": True,
            "mix_mode": "none",
        },
        {
            "variant": "w/o Two-Stage Fine-Tuning",
            "use_class_weights": True,
            "use_augmentation": True,
            "dropout": 0.3,
            "two_stage": False,
            "mix_mode": "none",
        },
    ]

    rows = []
    for idx, ab in enumerate(ablations):
        tag = f"ablation_{idx}"
        cfg = TrainConfig(
            model_name=model_name,
            epochs=epochs,
            stage1_epochs=stage1_epochs if bool(ab["two_stage"]) else 0,
            batch_size=batch_size,
            lr=1e-4,
            dropout=float(ab["dropout"]),
            optimizer="adamw",
            use_class_weights=bool(ab["use_class_weights"]),
            use_augmentation=bool(ab["use_augmentation"]),
            two_stage=bool(ab["two_stage"]),
            mix_mode=str(ab["mix_mode"]),
            seed=seed,
            run_tag=tag,
        )
        res = train_model(cfg, save_checkpoint=False)
        rows.append(
            {
                "variant": ab["variant"],
                "class_weights": "✓" if ab["use_class_weights"] else "✗",
                "augmentation": "✓" if ab["use_augmentation"] else "✗",
                "dropout": "✓" if float(ab["dropout"]) > 0 else "✗",
                "two_stage": "✓" if ab["two_stage"] else "✗",
                "cutmix": "✓" if ab["mix_mode"] == "cutmix" else "✗",
                "val_acc": res["best_val_acc"],
                "val_macro_f1": res["best_val_macro_f1"],
                "val_loss": res["best_val_loss"],
                "overfit_gap": res["overfitting_analysis"]["final_acc_gap"],
            }
        )

    df = pd.DataFrame(rows)
    out_csv = METRICS_DIR / "ablation_study.csv"
    df.to_csv(out_csv, index=False)
    _plot_bar_results(
        df,
        "variant",
        f"Ablation Çalışması ({model_name} — Doğrulama Seti)",
        PLOTS_DIR / "ablation_study.png",
    )
    print(f"\n[OK] Ablation study saved -> {out_csv}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled experiments and/or ablation study.")
    parser.add_argument("--suite", choices=["experiments", "ablation", "both"], default="both")
    parser.add_argument("--model", type=str, default="resnet50")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--stage1-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    if args.suite in {"experiments", "both"}:
        run_experimental_study(
            model_name=args.model,
            epochs=args.epochs,
            stage1_epochs=args.stage1_epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    if args.suite in {"ablation", "both"}:
        run_ablation_study(
            model_name=args.model,
            epochs=args.epochs,
            stage1_epochs=args.stage1_epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
