"""
dermasense_plot.py
------------------
Generates all figures needed for the DermaSense project report:

  1. Class distribution bar chart (raw dataset)
  2. Training curves (loss, accuracy, weighted-F1) for each model
  3. Confusion matrix for each model + ensemble
  4. Per-class ROC curves for the ensemble
  5. Accuracy comparison bar chart (individual models vs ensemble)

Usage:
    python src/dermasense_plot.py --split test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe on servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MODELS            = ["densenet121", "mobilenetv2", "efficientnet_b0"]
CLASS_LABELS      = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 – class distribution
# ─────────────────────────────────────────────────────────────────────────────

def plot_class_distribution(out_dir: Path) -> None:
    meta = ROOT / "data" / "raw" / "HAM10000_metadata.csv"
    if not meta.exists():
        print("[SKIP] metadata CSV not found")
        return

    df     = pd.read_csv(meta)
    counts = df["dx"].value_counts().reindex(CANONICAL_CLASSES)

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(CLASS_LABELS, counts.values, color=sns.color_palette("Set2", 7))
    ax.set_title("HAM10000 – Class Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Skin Lesion Type")
    ax.set_ylabel("Number of Images")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                str(val), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close(fig)
    print("  Saved: class_distribution.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 – training curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(model_name: str, history_path: Path, out_dir: Path) -> None:
    with open(history_path) as f:
        data = json.load(f)
    hist = data["history"]

    epochs   = [h["epoch"] for h in hist]
    stages   = [h["stage"] for h in hist]
    loss     = [h["train_loss"] for h in hist]
    acc      = [h.get("accuracy") or 0.0 for h in hist]
    wf1      = [h.get("weighted_f1") or 0.0 for h in hist]

    # Epoch indices are per-stage; make them global for plotting
    global_ep = []
    ep_offset  = 0
    prev_stage = stages[0]
    for i, (s, e) in enumerate(zip(stages, epochs)):
        if s != prev_stage:
            ep_offset += epochs[i - 1]
            prev_stage = s
        global_ep.append(ep_offset + e)

    # Stage boundary
    s1_end = max(global_ep[i] for i, s in enumerate(stages) if s == 1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle(f"{model_name} – Training Curves", fontsize=13, fontweight="bold")

    for ax, values, ylabel in zip(
        axes,
        [loss, acc, wf1],
        ["Train Loss", "Val Accuracy", "Val Weighted-F1"],
    ):
        ax.plot(global_ep, values, linewidth=1.5)
        ax.axvline(s1_end, color="grey", linestyle="--", linewidth=1,
                   label="Stage 1 → 2")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fname = out_dir / f"{model_name}_training_curves.png"
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"  Saved: {fname.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 – confusion matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    cm  = confusion_matrix(y_true, y_pred, labels=list(range(7)))
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_LABELS)
    disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")
    ax.set_title(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 – per-class ROC curves (ensemble)
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    y_bin = label_binarize(y_true, classes=list(range(7)))
    colors = sns.color_palette("tab10", 7)

    fig, ax = plt.subplots(figsize=(8, 7))
    for i, (cls, col) in enumerate(zip(CLASS_LABELS, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        auc_val     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, linewidth=1.8,
                label=f"{cls} (AUC={auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 – accuracy comparison bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_accuracy_comparison(results: dict, out_path: Path) -> None:
    names = list(results.keys())
    accs  = [results[n].get("accuracy", 0.0) or 0.0 for n in names]
    wf1s  = [results[n].get("weighted_f1", 0.0) or 0.0 for n in names]

    x = np.arange(len(names))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - w / 2, accs, w, label="Accuracy",    color="#4C72B0")
    bars2 = ax.bar(x + w / 2, wf1s, w, label="Weighted F1", color="#DD8452")

    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("efficientnet_b0", "EffNetB0")
                          .replace("densenet121", "DenseNet121")
                          .replace("mobilenetv2", "MobileNetV2")
                          .replace("ensemble", "Ensemble")
                        for n in names], fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison – Accuracy & Weighted F1", fontsize=12,
                 fontweight="bold")
    ax.legend()
    ax.axhline(0.90, color="red", linestyle="--", linewidth=1, label="90% target")
    ax.legend()

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Inference helper (re-run models to collect predictions)
# ─────────────────────────────────────────────────────────────────────────────

def collect_predictions(
    split: str,
    data_root: str,
    output_dir: str,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Returns {model_name: (y_true, y_prob)} for each available checkpoint.
    Also adds an 'ensemble' key.
    """
    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets

    from src.dermasense_models import get_dermasense_model
    from src.transforms import val_transform

    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("cpu")
    )

    ds = datasets.ImageFolder(
        f"{data_root}/{split}",
        transform=val_transform(224),
    )
    loader = DataLoader(ds, batch_size=32, shuffle=False,
                        num_workers=2, pin_memory=True)

    predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    all_probs:   list[np.ndarray] = []
    y_true_ref:  np.ndarray | None = None

    for mname in MODELS:
        ckpt = Path(output_dir) / mname / f"{mname}_best.pth"
        if not ckpt.exists():
            continue

        model = get_dermasense_model(mname, num_classes=7, pretrained=False)
        ckpt_data = torch.load(ckpt, map_location=device)
        model.load_state_dict(ckpt_data["model"], strict=True)
        model = model.to(device).eval()

        y_true, probs = [], []
        with torch.no_grad():
            for imgs, targets in loader:
                p = torch.softmax(model(imgs.to(device)), dim=1).cpu().numpy()
                probs.append(p)
                y_true.extend(targets.numpy().tolist())

        y_true_arr = np.array(y_true, dtype=int)
        y_prob_arr = np.concatenate(probs, axis=0)

        predictions[mname] = (y_true_arr, y_prob_arr)
        all_probs.append(y_prob_arr)

        if y_true_ref is None:
            y_true_ref = y_true_arr

    if len(all_probs) >= 2 and y_true_ref is not None:
        ens_probs = np.mean(np.stack(all_probs, axis=0), axis=0)
        predictions["ensemble"] = (y_true_ref, ens_probs)

    return predictions


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split",      default="test", choices=["val", "test"])
    ap.add_argument("--data_root",  default=str(ROOT / "data" / "splits"))
    ap.add_argument("--output_dir", default=str(ROOT / "outputs"))
    args = ap.parse_args()

    fig_dir = Path(args.output_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("── Generating plots ────────────────────────────────────────────")

    # 1. Class distribution
    plot_class_distribution(fig_dir)

    # 2. Training curves (one per model)
    for mname in MODELS:
        hist_path = Path(args.output_dir) / mname / "train_history.json"
        if hist_path.exists():
            plot_training_curves(mname, hist_path, fig_dir)

    # 3–5. Need predictions
    print(f"\nCollecting predictions on '{args.split}' split …")
    preds = collect_predictions(args.split, args.data_root, args.output_dir)

    if not preds:
        print("[WARN] No checkpoints found – skipping confusion matrices / ROC.")
        return

    # Load ensemble results for comparison chart
    results_path = Path(args.output_dir) / f"ensemble_{args.split}_results.json"
    results_summary: dict = {}
    if results_path.exists():
        with open(results_path) as f:
            results_summary = json.load(f)

    # 3. Confusion matrices
    for name, (y_true, y_prob) in preds.items():
        y_pred = np.argmax(y_prob, axis=1)
        plot_confusion_matrix(
            y_true, y_pred,
            title=f"Confusion Matrix – {name}",
            out_path=fig_dir / f"cm_{name}.png",
        )

    # 4. ROC curves (ensemble or best available)
    roc_key = "ensemble" if "ensemble" in preds else next(iter(preds))
    y_true_roc, y_prob_roc = preds[roc_key]
    plot_roc_curves(
        y_true_roc, y_prob_roc,
        title=f"Per-Class ROC Curves – {roc_key}",
        out_path=fig_dir / f"roc_{roc_key}.png",
    )

    # 5. Accuracy comparison (from saved results JSON if available)
    if results_summary:
        plot_accuracy_comparison(
            results_summary,
            out_path=fig_dir / "accuracy_comparison.png",
        )
    else:
        # Build on-the-fly from collected predictions
        from src.utils import compute_metrics
        live_results = {}
        for name, (y_true, y_prob) in preds.items():
            m = compute_metrics(y_true, y_prob=y_prob, dataset="ham10000")
            live_results[name] = m
        plot_accuracy_comparison(
            live_results,
            out_path=fig_dir / "accuracy_comparison.png",
        )

    print(f"\nAll figures saved to: {fig_dir}")


if __name__ == "__main__":
    main()
