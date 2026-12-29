"""End-to-end pipeline runner for TrashNet Deep Learning Course Project.

Usage:
  python -m src.run_all --mode quick   # Fast verification (classical + SimpleCNN + ResNet-50 + MobileNetV3-Small)
  python -m src.run_all --mode full    # Full course study (+ EfficientNet-B0, ViT-B/16, Experiments & Ablation)
"""

from __future__ import annotations

import argparse
import json

from src.config import METRICS_DIR, RANDOM_SEED, TrainConfig, ensure_dirs, get_environment_info
from src.download_data import download_and_extract
from src.eda import run_eda
from src.evaluate import evaluate_all
from src.experiments import run_ablation_study, run_experimental_study
from src.preprocessing import build_splits
from src.train import train_classical_baselines, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full TrashNet project pipeline.")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    ensure_dirs()
    env_info = get_environment_info()
    with open(METRICS_DIR / "environment_info.json", "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2, ensure_ascii=False)
    print("\n=== ENVIRONMENT INFO ===")
    for k, v in env_info.items():
        print(f"  {k}: {v}")

    # 1. Dataset & Stratified Splits (70 / 15 / 15)
    dataset_root = download_and_extract(force=False)
    build_splits(dataset_root=dataset_root, seed=args.seed, force=False)

    # 2. Exploratory Data Analysis
    run_eda()

    # 3. Classical ML Baselines (HOG + Color Histograms -> SVM & Random Forest)
    train_classical_baselines(seed=args.seed)

    # 4. Deep Learning Models
    if args.mode == "quick":
        dl_configs = [
            TrainConfig(model_name="simple_cnn", epochs=12, stage1_epochs=0, lr=1e-3, two_stage=False, pretrained=False, use_class_weights=False, seed=args.seed),
            TrainConfig(model_name="resnet50", epochs=12, stage1_epochs=4, lr=1e-4, stage1_lr=1e-3, use_class_weights=True, seed=args.seed),
            TrainConfig(model_name="mobilenet_v3_small", epochs=12, stage1_epochs=4, lr=2e-4, stage1_lr=1e-3, use_class_weights=True, seed=args.seed),
        ]
    else:
        dl_configs = [
            TrainConfig(model_name="simple_cnn", epochs=25, stage1_epochs=0, lr=1e-3, two_stage=False, pretrained=False, use_class_weights=False, seed=args.seed),
            TrainConfig(model_name="resnet50", epochs=30, stage1_epochs=8, lr=1e-4, stage1_lr=1e-3, use_class_weights=True, seed=args.seed),
            TrainConfig(model_name="mobilenet_v3_small", epochs=25, stage1_epochs=6, lr=2e-4, stage1_lr=1e-3, use_class_weights=True, seed=args.seed),
            TrainConfig(model_name="mobilenet_v3_large", epochs=25, stage1_epochs=6, lr=1e-4, stage1_lr=1e-3, use_class_weights=True, seed=args.seed),
            TrainConfig(model_name="efficientnet_b0", epochs=25, stage1_epochs=6, lr=1e-4, stage1_lr=1e-3, use_class_weights=True, seed=args.seed),
            TrainConfig(model_name="vit_b_16", epochs=20, stage1_epochs=5, lr=5e-5, stage1_lr=5e-4, batch_size=16, use_class_weights=True, seed=args.seed),
        ]

    for cfg in dl_configs:
        train_model(cfg, save_checkpoint=True)

    # 5. Controlled Experimental Study & Ablation Study (Full mode)
    if args.mode == "full":
        run_experimental_study(model_name="resnet50", epochs=12, stage1_epochs=4, seed=args.seed)
        run_ablation_study(model_name="resnet50", epochs=12, stage1_epochs=4, seed=args.seed)

    # 6. Final Evaluation strictly on the isolated Test split
    df = evaluate_all()
    if not df.empty:
        print("\n=== FINAL TEST SET COMPARISON ===")
        print(df[["run_id", "test_accuracy", "macro_f1", "trash_f1", "model_size_mb", "latency_ms"]].to_string(index=False))


if __name__ == "__main__":
    main()
