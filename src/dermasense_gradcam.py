"""
dermasense_gradcam.py
----------------------
Generates Grad-CAM visualisations for a random sample of test images,
overlaying the activation heatmap on the original dermoscopy image.

Requires: pip install grad-cam  (already in requirements.txt)

Usage:
    python src/dermasense_gradcam.py --model densenet121 --n_samples 16
    python src/dermasense_gradcam.py --model ensemble    --n_samples 16
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import datasets

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dermasense_models import get_dermasense_model
from src.transforms import val_transform

CANONICAL_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_LABELS      = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]


# ─────────────────────────────────────────────────────────────────────────────
# Target-layer lookup per architecture
# ─────────────────────────────────────────────────────────────────────────────

def get_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    n = model_name.lower().replace("-", "_")
    if n == "densenet121":
        # Last dense block transition
        return model.features.denseblock4.denselayer16.conv2
    if n == "mobilenetv2":
        # Last inverted residual block
        return model.features[-1][0]
    if n == "efficientnet_b0":
        # Last MBConv block
        return model.features[-1][0]
    raise ValueError(f"No target layer defined for '{model_name}'")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_single_model(model_name: str, output_dir: Path, device: torch.device) -> nn.Module:
    ckpt_path = output_dir / model_name / f"{model_name}_best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model = get_dermasense_model(model_name, num_classes=7, pretrained=False)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval()


def overlay_heatmap(image: np.ndarray, cam: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend a [0,1] CAM heatmap over an RGB uint8 image."""
    import cv2
    cam_uint8  = np.uint8(255 * cam)
    heatmap    = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap    = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay    = (alpha * heatmap + (1 - alpha) * image).astype(np.uint8)
    return overlay


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",      default="densenet121",
                    choices=["densenet121", "mobilenetv2", "efficientnet_b0", "ensemble"])
    ap.add_argument("--n_samples",  type=int, default=16)
    ap.add_argument("--split",      default="test", choices=["val", "test"])
    ap.add_argument("--data_root",  default=str(ROOT / "data" / "splits"))
    ap.add_argument("--output_dir", default=str(ROOT / "outputs"))
    args = ap.parse_args()

    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
    except ImportError:
        print("Install grad-cam:  pip install grad-cam")
        sys.exit(1)

    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("cpu")
    )

    output_dir = Path(args.output_dir)
    fig_dir    = output_dir / "figures" / "gradcam"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ── dataset ───────────────────────────────────────────────────────────
    ds = datasets.ImageFolder(
        f"{args.data_root}/{args.split}",
        transform=val_transform(224),
    )

    # ── models + target layers ────────────────────────────────────────────
    model_names = (
        ["densenet121", "mobilenetv2", "efficientnet_b0"]
        if args.model == "ensemble"
        else [args.model]
    )

    models_list = []
    target_layers = []
    for mname in model_names:
        m = load_single_model(mname, output_dir, device)
        models_list.append(m)
        target_layers.append(get_target_layer(m, mname))

    # ── sample images (stratified: 2–3 per class) ─────────────────────────
    rng    = np.random.default_rng(42)
    indices: list[int] = []
    per_class = max(1, args.n_samples // 7)
    for cls_idx in range(7):
        cls_indices = [i for i, (_, l) in enumerate(ds.samples) if l == cls_idx]
        chosen = rng.choice(cls_indices,
                            size=min(per_class, len(cls_indices)),
                            replace=False)
        indices.extend(chosen.tolist())
    indices = indices[:args.n_samples]

    # ── generate and save ──────────────────────────────────────────────────
    cols     = 4
    rows     = (len(indices) + cols - 1) // cols
    fig_main = plt.figure(figsize=(cols * 4, rows * 4))
    fig_main.suptitle(f"Grad-CAM – {args.model}", fontsize=14, fontweight="bold")

    for plot_i, idx in enumerate(indices, start=1):
        img_path, true_label = ds.samples[idx]
        img_pil  = Image.open(img_path).convert("RGB").resize((224, 224))
        img_np   = np.array(img_pil, dtype=np.float32) / 255.0
        img_t    = val_transform(224)(img_pil).unsqueeze(0).to(device)

        # Average CAMs from all models (supports ensemble)
        cams = []
        pred_label = None
        for m, tl in zip(models_list, target_layers):
            cam_gen = GradCAM(model=m, target_layers=[tl])
            grayscale_cam = cam_gen(input_tensor=img_t, targets=None)  # type: ignore[arg-type]
            cams.append(grayscale_cam[0])
            # Use first model's prediction for display
            if pred_label is None:
                with torch.no_grad():
                    logits = m(img_t)
                    pred_label = int(torch.argmax(logits, dim=1).item())

        mean_cam = np.mean(np.stack(cams, axis=0), axis=0)
        overlay  = show_cam_on_image(img_np, mean_cam, use_rgb=True)

        ax = fig_main.add_subplot(rows, cols, plot_i)
        ax.imshow(overlay)
        correct = "✓" if pred_label == true_label else "✗"
        ax.set_title(
            f"True: {CLASS_LABELS[true_label]}\n"
            f"Pred: {CLASS_LABELS[pred_label]} {correct}",
            fontsize=8,
        )
        ax.axis("off")

    plt.tight_layout()
    out_path = fig_dir / f"gradcam_{args.model}_{args.split}.png"
    fig_main.savefig(out_path, dpi=150)
    plt.close(fig_main)
    print(f"Grad-CAM figure saved to: {out_path}")


if __name__ == "__main__":
    main()
