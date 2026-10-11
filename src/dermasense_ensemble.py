"""
dermasense_ensemble.py
-----------------------
Evaluates individual checkpoints and the probability-averaging ensemble
on the held-out test set.

Usage:
    # Evaluate all three models + ensemble on test set
    python src/dermasense_ensemble.py --split test

    # Evaluate only validation set
    python src/dermasense_ensemble.py --split val
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from src.dermasense_models import get_dermasense_model
from src.transforms import val_transform
from src.utils import compute_metrics, save_json

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MODELS            = ["densenet121", "mobilenetv2", "efficientnet_b0"]
IMAGE_SIZE        = 224


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(model_name: str, checkpoint: Path, device: torch.device) -> nn.Module:
    model = get_dermasense_model(model_name, num_classes=7, pretrained=False)
    ckpt  = torch.load(checkpoint, map_location=device)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def get_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    y_true, probs = [], []
    for imgs, targets in loader:
        imgs = imgs.to(device)
        p    = torch.softmax(model(imgs), dim=1).cpu().numpy()
        probs.append(p)
        y_true.extend(targets.numpy().tolist())
    return (
        np.array(y_true, dtype=int),
        np.concatenate(probs, axis=0),
    )


def print_metrics(name: str, metrics: dict) -> None:
    acc  = metrics.get("accuracy",    0.0) or 0.0
    wf1  = metrics.get("weighted_f1", 0.0) or 0.0
    mauc = metrics.get("macro_roc_auc_ovr", None)
    print(
        f"  {name:<20s}  acc={acc:.4f}  wF1={wf1:.4f}"
        + (f"  macro-AUC={mauc:.4f}" if mauc else "")
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split",       default="test", choices=["val", "test"])
    ap.add_argument("--data_root",   default=str(ROOT / "data" / "splits"))
    ap.add_argument("--output_dir",  default=str(ROOT / "outputs"))
    ap.add_argument("--batch_size",  type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    device = best_device()
    print(f"Device: {device}  |  Split: {args.split}\n")

    ds = datasets.ImageFolder(
        f"{args.data_root}/{args.split}",
        transform=val_transform(IMAGE_SIZE),
    )
    if ds.classes != CANONICAL_CLASSES:
        raise ValueError(
            f"Class mismatch.\nExpected: {CANONICAL_CLASSES}\nFound: {ds.classes}"
        )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    print(f"Dataset size: {len(ds)}\n")

    all_probs: list[np.ndarray] = []
    y_true_ref: np.ndarray | None = None
    results: dict[str, dict] = {}

    print("── Individual models ──────────────────────────────────────────")
    for mname in MODELS:
        ckpt = Path(args.output_dir) / mname / f"{mname}_best.pth"
        if not ckpt.exists():
            print(f"  [SKIP] checkpoint not found: {ckpt}")
            continue

        model = load_model(mname, ckpt, device)
        y_true, probs = get_probabilities(model, loader, device)

        if y_true_ref is None:
            y_true_ref = y_true
        elif not np.array_equal(y_true, y_true_ref):
            raise RuntimeError("y_true mismatch between models – check loaders.")

        metrics = compute_metrics(y_true, y_prob=probs, dataset="ham10000")
        results[mname] = metrics
        print_metrics(mname, metrics)
        all_probs.append(probs)

    # ── Ensemble ──────────────────────────────────────────────────────────
    if len(all_probs) >= 2 and y_true_ref is not None:
        print("\n── Ensemble ───────────────────────────────────────────────────")
        ensemble_probs  = np.mean(np.stack(all_probs, axis=0), axis=0)
        ensemble_metrics = compute_metrics(
            y_true_ref, y_prob=ensemble_probs, dataset="ham10000"
        )
        results["ensemble"] = ensemble_metrics
        print_metrics("ensemble", ensemble_metrics)

    # ── Save ──────────────────────────────────────────────────────────────
    out_path = Path(args.output_dir) / f"ensemble_{args.split}_results.json"
    save_json(results, out_path)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
