"""
prepare_data.py
---------------
Splits the HAM10000 dataset into train/val/test by lesion_id (no leakage),
applies oversampling to balance minority classes, and writes an ImageFolder
directory tree under data/splits/.

Usage:
    python src/prepare_data.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
REPO_ROOT   = Path(__file__).resolve().parents[1]
META_CSV    = REPO_ROOT / "data" / "raw" / "HAM10000_metadata.csv"
IMG_DIRS    = [
    REPO_ROOT / "data" / "raw" / "HAM10000_images_part_1",
    REPO_ROOT / "data" / "raw" / "HAM10000_images_part_2",
]
SPLITS_DIR  = REPO_ROOT / "data" / "splits"

# Canonical class order (alphabetical)
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# Split fractions (lesion-level)
VAL_FRAC  = 0.10
TEST_FRAC = 0.10
SEED      = 42


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def find_image(image_id: str) -> Path | None:
    """Return the path to image_id.jpg searching both part directories."""
    for d in IMG_DIRS:
        p = d / f"{image_id}.jpg"
        if p.exists():
            return p
    return None


def copy_images(records: pd.DataFrame, split: str) -> None:
    """Copy (or symlink) images into data/splits/<split>/<class>/."""
    for _, row in records.iterrows():
        src = find_image(row["image_id"])
        if src is None:
            print(f"  [WARN] missing image: {row['image_id']}")
            continue
        dst_dir = SPLITS_DIR / split / row["dx"]
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)


def oversample_train(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Duplicate minority-class images so each class reaches
    the count of the *second-largest* class (capped to avoid
    exploding the majority class nv).
    """
    counts      = train_df["dx"].value_counts()
    # Target: second-largest class size (avoids inflating nv too much)
    target      = int(counts.sort_values(ascending=False).iloc[1])
    frames      = [train_df]
    for cls in CLASSES:
        cls_df  = train_df[train_df["dx"] == cls]
        deficit = target - len(cls_df)
        if deficit > 0:
            extra = cls_df.sample(
                n=deficit,
                replace=True,
                random_state=SEED,
            )
            frames.append(extra)
    return pd.concat(frames, ignore_index=True)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    df = pd.read_csv(META_CSV)

    # One row per lesion (to split without leakage)
    lesions = df.drop_duplicates("lesion_id")[["lesion_id", "dx"]]

    # Stratified split: train / val / test
    train_val_lesions, test_lesions = train_test_split(
        lesions,
        test_size=TEST_FRAC,
        stratify=lesions["dx"],
        random_state=SEED,
    )
    train_lesions, val_lesions = train_test_split(
        train_val_lesions,
        test_size=VAL_FRAC / (1 - TEST_FRAC),
        stratify=train_val_lesions["dx"],
        random_state=SEED,
    )

    # Map every image to its split
    train_ids = set(train_lesions["lesion_id"])
    val_ids   = set(val_lesions["lesion_id"])
    test_ids  = set(test_lesions["lesion_id"])

    train_df = df[df["lesion_id"].isin(train_ids)].copy()
    val_df   = df[df["lesion_id"].isin(val_ids)].copy()
    test_df  = df[df["lesion_id"].isin(test_ids)].copy()

    # Oversample training set
    train_df = oversample_train(train_df)

    print("Split sizes (images):")
    for name, subset in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"  {name:5s}: {len(subset):5d}  |  "
              + "  ".join(f"{c}:{len(subset[subset['dx']==c])}" for c in CLASSES))

    # Write ImageFolder directories
    if SPLITS_DIR.exists():
        shutil.rmtree(SPLITS_DIR)

    print("\nCopying images …")
    copy_images(train_df, "train")
    copy_images(val_df,   "val")
    copy_images(test_df,  "test")

    # Save CSVs for reference
    (SPLITS_DIR / "csv").mkdir(parents=True, exist_ok=True)
    train_df.to_csv(SPLITS_DIR / "csv" / "train.csv", index=False)
    val_df.to_csv(  SPLITS_DIR / "csv" / "val.csv",   index=False)
    test_df.to_csv( SPLITS_DIR / "csv" / "test.csv",  index=False)

    print("\nDone. ImageFolder structure written to:", SPLITS_DIR)


if __name__ == "__main__":
    main()
