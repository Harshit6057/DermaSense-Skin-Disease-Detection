"""
dermasense_train.py
-------------------
Trains DenseNet121, MobileNetV2 or EfficientNetB0 on HAM10000 using a
two-stage fine-tuning strategy to exceed 90 % accuracy.

Stage 1  (frozen backbone, N1 epochs)
    Only the classification head is updated with a higher learning rate.
    This warms the head before the pretrained backbone is disturbed.

Stage 2  (full fine-tune, N2 epochs)
    All layers are unfrozen.  Backbone uses a 10× lower learning rate than
    the head (differential learning rates) to preserve pretrained features.

Additional techniques:
    • Class-weighted cross-entropy (handles HAM10000 imbalance)
    • Cosine-annealing LR scheduler (smooth decay)
    • AMP (mixed precision) when CUDA is available
    • Early stopping on validation weighted-F1
    • Best model checkpoint saved to outputs/<model_name>/

Usage:
    python src/dermasense_train.py --model densenet121
    python src/dermasense_train.py --model mobilenetv2
    python src/dermasense_train.py --model efficientnet_b0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ── project root on sys.path ───────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision import datasets

from src.dermasense_models import (
    freeze_backbone,
    get_dermasense_model,
    get_param_groups,
    unfreeze_backbone,
)
from src.transforms import train_transform, val_transform
from src.utils import compute_metrics, save_json, seed_everything

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
DEFAULTS = {
    "data_root":      str(ROOT / "data" / "splits"),
    "output_dir":     str(ROOT / "outputs"),
    "num_classes":    7,
    "seed":           42,
    # Stage 1 – head warm-up
    "stage1_epochs":  10,
    "head_lr":        1e-3,
    # Stage 2 – full fine-tune
    "stage2_epochs":  40,
    "backbone_lr":    1e-4,
    "weight_decay":   1e-4,
    "batch_size":     32,
    "num_workers":    2,
    "patience":       10,          # early-stop patience
    "image_size":     224,         # EfficientNetB0 can use 224 as well
}

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_class_weights(dataset: datasets.ImageFolder, num_classes: int) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.int64)
    for _, label in dataset.samples:
        counts[label] += 1
    w = 1.0 / np.maximum(counts, 1)
    w = w / w.sum() * num_classes
    return torch.tensor(w, dtype=torch.float32)


def build_loaders(
    data_root: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader, list[str]]:
    train_ds = datasets.ImageFolder(
        f"{data_root}/train",
        transform=train_transform(image_size),
    )
    val_ds = datasets.ImageFolder(
        f"{data_root}/val",
        transform=val_transform(image_size),
    )

    if train_ds.classes != CANONICAL_CLASSES:
        raise ValueError(
            f"Class ordering mismatch.\nExpected: {CANONICAL_CLASSES}\n"
            f"Found:    {train_ds.classes}"
        )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, train_ds.classes


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    model.eval()
    y_true, probs = [], []
    for imgs, targets in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        p = torch.softmax(logits, dim=1).cpu().numpy()
        probs.append(p)
        y_true.extend(targets.numpy().tolist())
    return compute_metrics(
        np.array(y_true, dtype=int),
        y_prob=np.concatenate(probs, axis=0),
        dataset="ham10000",
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: GradScaler | None,
) -> float:
    model.train()
    total_loss = 0.0
    for imgs, targets in loader:
        imgs, targets = imgs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with autocast():
                loss = criterion(model(imgs), targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss = criterion(model(imgs), targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)


# ─────────────────────────────────────────────────────────────────────────────
# Training stages
# ─────────────────────────────────────────────────────────────────────────────

def run_stage(
    stage: int,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    scheduler,
    device: torch.device,
    scaler: GradScaler | None,
    max_epochs: int,
    patience: int,
    outdir: Path,
    model_name: str,
    history: list,
) -> float:
    best_f1      = -1.0
    no_improve   = 0

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        metrics = evaluate(model, val_loader, device)
        scheduler.step()

        wf1 = float(metrics.get("weighted_f1") or 0.0)
        acc = float(metrics.get("accuracy") or 0.0)

        row = {
            "stage": stage,
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            **{k: round(v, 5) if v is not None else None
               for k, v in metrics.items()},
        }
        history.append(row)

        print(
            f"[S{stage} {epoch:03d}/{max_epochs}] "
            f"loss={train_loss:.4f}  acc={acc:.4f}  wF1={wf1:.4f}"
        )

        if wf1 > best_f1:
            best_f1    = wf1
            no_improve = 0
            torch.save(
                {"model": model.state_dict(),
                 "model_name": model_name,
                 "classes": CANONICAL_CLASSES},
                outdir / f"{model_name}_best.pth",
            )
            save_json(metrics, outdir / "best_val_metrics.json")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stop (patience={patience})")
                break

    return best_f1


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model", required=True,
        choices=["densenet121", "mobilenetv2", "efficientnet_b0"],
    )
    ap.add_argument("--data_root",     default=DEFAULTS["data_root"])
    ap.add_argument("--output_dir",    default=DEFAULTS["output_dir"])
    ap.add_argument("--batch_size",    type=int,   default=DEFAULTS["batch_size"])
    ap.add_argument("--stage1_epochs", type=int,   default=DEFAULTS["stage1_epochs"])
    ap.add_argument("--stage2_epochs", type=int,   default=DEFAULTS["stage2_epochs"])
    ap.add_argument("--head_lr",       type=float, default=DEFAULTS["head_lr"])
    ap.add_argument("--backbone_lr",   type=float, default=DEFAULTS["backbone_lr"])
    ap.add_argument("--weight_decay",  type=float, default=DEFAULTS["weight_decay"])
    ap.add_argument("--patience",      type=int,   default=DEFAULTS["patience"])
    ap.add_argument("--image_size",    type=int,   default=DEFAULTS["image_size"])
    ap.add_argument("--num_workers",   type=int,   default=DEFAULTS["num_workers"])
    args = ap.parse_args()

    seed_everything(DEFAULTS["seed"])
    device = best_device()
    print(f"Device: {device}")

    outdir = Path(args.output_dir) / args.model
    outdir.mkdir(parents=True, exist_ok=True)

    # ── data ─────────────────────────────────────────────────────────────────
    train_loader, val_loader, classes = build_loaders(
        args.data_root, args.image_size, args.batch_size, args.num_workers
    )
    print(f"Train: {len(train_loader.dataset)}  Val: {len(val_loader.dataset)}")

    # ── model ────────────────────────────────────────────────────────────────
    model = get_dermasense_model(
        args.model, num_classes=DEFAULTS["num_classes"], pretrained=True
    ).to(device)

    # ── loss ─────────────────────────────────────────────────────────────────
    cw = compute_class_weights(
        train_loader.dataset, DEFAULTS["num_classes"]  # type: ignore[arg-type]
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw)

    # AMP scaler (CUDA only)
    scaler = GradScaler() if device.type == "cuda" else None

    history: list[dict] = []

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 1 — warm-up head only
    # ─────────────────────────────────────────────────────────────────────────
    print("\n── Stage 1: head warm-up ──────────────────────────────────────")
    freeze_backbone(model, args.model)

    head_params = [p for p in model.parameters() if p.requires_grad]
    opt1 = optim.AdamW(head_params, lr=args.head_lr,
                       weight_decay=args.weight_decay)
    sched1 = optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.stage1_epochs)

    run_stage(
        stage=1,
        model=model, train_loader=train_loader, val_loader=val_loader,
        optimizer=opt1, criterion=criterion, scheduler=sched1,
        device=device, scaler=scaler,
        max_epochs=args.stage1_epochs, patience=args.patience,
        outdir=outdir, model_name=args.model, history=history,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 2 — full fine-tune with differential LRs
    # ─────────────────────────────────────────────────────────────────────────
    print("\n── Stage 2: full fine-tune ────────────────────────────────────")
    unfreeze_backbone(model)

    param_groups = get_param_groups(
        model, args.model,
        head_lr=args.head_lr * 0.5,       # head: slightly reduced
        backbone_lr=args.backbone_lr,      # backbone: 10× lower
    )
    opt2 = optim.AdamW(param_groups, weight_decay=args.weight_decay)
    sched2 = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.stage2_epochs)

    best_f1 = run_stage(
        stage=2,
        model=model, train_loader=train_loader, val_loader=val_loader,
        optimizer=opt2, criterion=criterion, scheduler=sched2,
        device=device, scaler=scaler,
        max_epochs=args.stage2_epochs, patience=args.patience,
        outdir=outdir, model_name=args.model, history=history,
    )

    # ── last checkpoint + history ─────────────────────────────────────────
    torch.save(
        {"model": model.state_dict(),
         "model_name": args.model,
         "classes": CANONICAL_CLASSES},
        outdir / f"{args.model}_last.pth",
    )
    save_json({"history": history}, outdir / "train_history.json")

    print(f"\nTraining complete. Best val weighted-F1: {best_f1:.5f}")
    print(f"Checkpoints saved to: {outdir}")


if __name__ == "__main__":
    main()
