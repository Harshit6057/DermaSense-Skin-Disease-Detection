"""
run_dermasense.py
-----------------
Convenience runner that executes the full DermaSense pipeline in order:

  Step 1  prepare_data   – split HAM10000 into train / val / test
  Step 2  train          – DenseNet121, MobileNetV2, EfficientNetB0 (sequential)
  Step 3  ensemble eval  – probability-averaging on test set
  Step 4  plots          – figures for report
  Step 5  gradcam        – Grad-CAM visualisations (optional)

Usage:
    # Full pipeline
    python run_dermasense.py

    # Skip data prep (already done) and Grad-CAM
    python run_dermasense.py --skip_prep --skip_gradcam

    # Train only one model
    python run_dermasense.py --models densenet121

    # Quick smoke-test (1 stage-1 epoch, 2 stage-2 epochs)
    python run_dermasense.py --quick
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd: list[str], step: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {step}")
    print(f"{'='*60}")
    result = subprocess.run(
        [sys.executable] + cmd,
        cwd=str(ROOT),
    )
    if result.returncode != 0:
        print(f"\n[ERROR] Step '{step}' failed (exit code {result.returncode})")
        sys.exit(result.returncode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models",       nargs="+",
                    default=["densenet121", "mobilenetv2", "efficientnet_b0"],
                    choices=["densenet121", "mobilenetv2", "efficientnet_b0"])
    ap.add_argument("--skip_prep",    action="store_true",
                    help="Skip data preparation (use existing data/splits)")
    ap.add_argument("--skip_train",   action="store_true")
    ap.add_argument("--skip_eval",    action="store_true")
    ap.add_argument("--skip_plots",   action="store_true")
    ap.add_argument("--skip_gradcam", action="store_true")
    ap.add_argument("--quick",        action="store_true",
                    help="Fast smoke-test: 1 + 2 epochs")
    ap.add_argument("--split",        default="test", choices=["val", "test"])
    args = ap.parse_args()

    stage1 = "1" if args.quick else "10"
    stage2 = "2" if args.quick else "40"

    # ── Step 1: data prep ─────────────────────────────────────────────────
    if not args.skip_prep:
        splits_ok = (
            (ROOT / "data" / "splits" / "train").exists() and
            (ROOT / "data" / "splits" / "val").exists() and
            (ROOT / "data" / "splits" / "test").exists()
        )
        if splits_ok:
            print("\n[INFO] data/splits already exists – skipping prepare_data.")
            print("       Use --skip_prep=False or delete data/splits to re-run.")
        else:
            run(["src/prepare_data.py"], "Step 1: Data Preparation")

    # ── Step 2: training ──────────────────────────────────────────────────
    if not args.skip_train:
        for model_name in args.models:
            run(
                [
                    "src/dermasense_train.py",
                    "--model",         model_name,
                    "--stage1_epochs", stage1,
                    "--stage2_epochs", stage2,
                ],
                f"Step 2: Train {model_name}",
            )

    # ── Step 3: ensemble evaluation ───────────────────────────────────────
    if not args.skip_eval:
        run(
            ["src/dermasense_ensemble.py", "--split", args.split],
            f"Step 3: Ensemble Evaluation ({args.split})",
        )

    # ── Step 4: plots ─────────────────────────────────────────────────────
    if not args.skip_plots:
        run(
            ["src/dermasense_plot.py", "--split", args.split],
            "Step 4: Generate Plots",
        )

    # ── Step 5: Grad-CAM ─────────────────────────────────────────────────
    if not args.skip_gradcam:
        run(
            ["src/dermasense_gradcam.py",
             "--model", "ensemble",
             "--split", args.split,
             "--n_samples", "16"],
            "Step 5: Grad-CAM Visualisations",
        )

    print("\n" + "="*60)
    print("  DermaSense pipeline complete.")
    print(f"  Results in: {ROOT / 'outputs'}")
    print("="*60)


if __name__ == "__main__":
    main()
