"""TrashNet dataset downloader and integrity verifier.

Primary Source (Kaggle):
  https://www.kaggle.com/datasets/feyzazkefe/trashnet
  Mirror of TrashNet (Thung & Yang, 2016 — Stanford CS229), 2,527 RGB images
  across 6 classes: cardboard, glass, metal, paper, plastic, trash.

Download order:
  1. Existing local copy in `data/raw/` (or `/kaggle/input/` if running on Kaggle)
  2. KaggleHub: `kagglehub.dataset_download("feyzazkefe/trashnet")`
  3. GitHub fallback: https://github.com/garythung/trashnet
  4. Hugging Face Hub fallback: `garythung/trashnet`
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

from src.config import CLASS_NAMES, RAW_DATA_DIR, ensure_dirs

KAGGLE_DATASET_ID = "feyzazkefe/trashnet"
KAGGLE_DATASET_URL = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET_ID}"
KAGGLE_INPUT_ROOTS = [
    Path("/kaggle/input/trashnet"),
    Path("/kaggle/input/feyzazkefe-trashnet"),
]

GITHUB_ZIP_URLS = [
    "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip",
    "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip",
]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _has_all_classes(path: Path) -> bool:
    return path.is_dir() and all((path / cls).is_dir() for cls in CLASS_NAMES)


def find_dataset_root(base_dir: Path = RAW_DATA_DIR) -> Optional[Path]:
    """Locate the directory containing all 6 TrashNet class subfolders.

    Handles both flat layouts and nested layouts such as:
      - data/raw/dataset-resized/<class>/
      - data/raw/dataset-resized/dataset-resized/<class>/
      - data/raw/trashnet/dataset-resized/<class>/
      - /kaggle/input/trashnet/dataset-resized/<class>/
    """
    search_roots = [base_dir, *KAGGLE_INPUT_ROOTS]

    for root in search_roots:
        if not root.exists():
            continue
        if _has_all_classes(root):
            return root
        # Search nested directories (preferring `dataset-resized` if multiple exist)
        nested_dirs = sorted(
            [p for p in root.rglob("*") if p.is_dir() and "__MACOSX" not in p.parts],
            key=lambda p: (0 if p.name == "dataset-resized" else 1, len(p.parts)),
        )
        for cand in nested_dirs:
            if _has_all_classes(cand):
                return cand
    return None


def verify_dataset(dataset_root: Path) -> int:
    """Count images per class and print a summary table."""
    total = 0
    print(f"\n[OK] Verified TrashNet dataset at: {dataset_root}")
    print(f"     Source: {KAGGLE_DATASET_URL}")
    print("-" * 42)
    for cls in CLASS_NAMES:
        cls_dir = dataset_root / cls
        imgs = [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        count = len(imgs)
        total += count
        print(f"  {cls:<12}: {count:4d} images")
    print("-" * 42)
    print(f"  {'TOTAL':<12}: {total:4d} images\n")
    return total


def _download_from_kagglehub(target_dir: Path) -> Optional[Path]:
    """Download `feyzazkefe/trashnet` via kagglehub and link/copy into data/raw/."""
    try:
        import kagglehub

        print(f"[INFO] Downloading TrashNet from Kaggle via kagglehub:\n       {KAGGLE_DATASET_URL}")
        cached_path = Path(kagglehub.dataset_download(KAGGLE_DATASET_ID))
        found = find_dataset_root(cached_path)
        if found is None:
            print(f"[WARN] kagglehub downloaded to {cached_path}, but 6 class folders were not found.")
            return None

        dest = target_dir / "dataset-resized"
        if dest.exists():
            shutil.rmtree(dest)
        # Copy into project data/raw/dataset-resized so paths stay self-contained
        shutil.copytree(found, dest)
        print(f"[OK] Prepared Kaggle dataset at: {dest}")
        return dest
    except Exception as exc:
        print(f"[WARN] kagglehub download failed: {exc}")
        return None


def _download_from_github(target_zip: Path) -> bool:
    for url in GITHUB_ZIP_URLS:
        try:
            print(f"[INFO] Downloading TrashNet fallback from GitHub:\n       {url}")
            urllib.request.urlretrieve(url, target_zip)
            if target_zip.exists() and target_zip.stat().st_size > 1_000_000:
                print(f"[OK] Downloaded {target_zip.stat().st_size / 1e6:.1f} MB")
                return True
        except Exception as exc:
            print(f"[WARN] GitHub download failed ({url}): {exc}")
    return False


def _download_from_huggingface(target_dir: Path) -> bool:
    """Fallback download via huggingface_hub if Kaggle/GitHub are unreachable."""
    try:
        from huggingface_hub import hf_hub_download

        print("[INFO] Attempting fallback download from Hugging Face (garythung/trashnet)...")
        zip_path = hf_hub_download(
            repo_id="garythung/trashnet",
            filename="dataset-resized.zip",
            repo_type="dataset",
        )
        shutil.copy2(zip_path, target_dir / "dataset-resized.zip")
        return True
    except Exception as exc:
        print(f"[WARN] Hugging Face fallback failed: {exc}")
        return False


def download_and_extract(force: bool = False) -> Path:
    """Ensure Kaggle `feyzazkefe/trashnet` is available locally and return its root folder."""
    ensure_dirs()
    existing = find_dataset_root(RAW_DATA_DIR)
    if existing and not force:
        verify_dataset(existing)
        return existing

    # 1. Primary: Kaggle dataset `feyzazkefe/trashnet` via kagglehub
    kaggle_root = _download_from_kagglehub(RAW_DATA_DIR)
    if kaggle_root is not None:
        verify_dataset(kaggle_root)
        return kaggle_root

    # 2. Fallback: GitHub / Hugging Face ZIP archive
    zip_path = RAW_DATA_DIR / "dataset-resized.zip"
    if not zip_path.exists() or force:
        ok = _download_from_github(zip_path)
        if not ok:
            ok = _download_from_huggingface(RAW_DATA_DIR)
        if not ok:
            raise RuntimeError(
                "Could not download TrashNet automatically.\n"
                f"Please download it manually from Kaggle:\n  {KAGGLE_DATASET_URL}\n"
                f"and extract `dataset-resized/` into: {RAW_DATA_DIR}"
            )

    print(f"[INFO] Extracting {zip_path.name} into {RAW_DATA_DIR}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DATA_DIR)

    # Remove macOS metadata folder if present inside the archive
    macos_dir = RAW_DATA_DIR / "__MACOSX"
    if macos_dir.exists():
        shutil.rmtree(macos_dir, ignore_errors=True)

    dataset_root = find_dataset_root(RAW_DATA_DIR)
    if not dataset_root:
        raise FileNotFoundError(
            f"Extraction finished, but expected class folders {CLASS_NAMES} "
            f"were not found inside {RAW_DATA_DIR}."
        )

    verify_dataset(dataset_root)
    return dataset_root


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and verify Kaggle feyzazkefe/trashnet dataset."
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    args = parser.parse_args()
    download_and_extract(force=args.force)


if __name__ == "__main__":
    main()
