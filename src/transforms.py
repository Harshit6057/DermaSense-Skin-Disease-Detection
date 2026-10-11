"""
transforms.py
-------------
Best-practice preprocessing and augmentation pipeline for HAM10000.

Key design decisions
--------------------
* ImageNet mean/std – all three backbones (DenseNet121, MobileNetV2,
  EfficientNetB0) were pretrained on ImageNet; using its statistics is
  the correct choice.
* Dermoscopy-specific augmentations at training time:
    - Random horizontal / vertical flip
    - Random rotation ±180 ° (skin lesions have no canonical orientation)
    - ColorJitter (brightness, contrast, saturation, hue) to handle
      device / staining variability
    - RandomGrayscale to encourage color-invariant features
    - GaussianBlur for mild noise robustness
    - RandomErasing to simulate partial occlusion / hair artefacts
* Validation / test: resize → centre-crop → normalize (no stochastic ops).
"""
from __future__ import annotations

from torchvision import transforms

# ──────────────────────────────────────────────────────────────────────────────
# ImageNet statistics (used for all three pretrained backbones)
# ──────────────────────────────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def train_transform(image_size: int = 224) -> transforms.Compose:
    """
    Augmentation pipeline for training.

    The pipeline is deliberately aggressive because HAM10000 is small and
    heavily imbalanced; strong augmentation is the primary defence against
    overfitting minority classes.
    """
    return transforms.Compose([
        # ── geometric ──────────────────────────────────────────────────────
        transforms.Resize((int(image_size * 1.15), int(image_size * 1.15))),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=180),
        # ── colour / texture ───────────────────────────────────────────────
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.2,
            hue=0.05,
        ),
        transforms.RandomGrayscale(p=0.05),
        transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
        # ── to tensor + normalize ──────────────────────────────────────────
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        # ── occlusion / hair simulation ────────────────────────────────────
        transforms.RandomErasing(
            p=0.3,
            scale=(0.02, 0.15),
            ratio=(0.3, 3.3),
            value="random",
        ),
    ])


def val_transform(image_size: int = 224) -> transforms.Compose:
    """Deterministic preprocessing for validation and test."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
