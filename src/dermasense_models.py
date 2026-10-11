"""
dermasense_models.py
---------------------
Builds the three target architectures for DermaSense:

    • DenseNet121   – strong feature reuse, good for small datasets
    • MobileNetV2   – lightweight, efficient inference
    • EfficientNetB0– compound-scaled, state-of-the-art accuracy/efficiency

All three are loaded from ImageNet pretrained weights and adapted with a
custom classifier head.  A two-stage fine-tuning strategy is used:
  Stage 1 (frozen backbone) – only the classification head is trained
  Stage 2 (full fine-tune)  – the entire network is trained with a
                               lower learning rate

Usage:
    from src.dermasense_models import get_dermasense_model, freeze_backbone, unfreeze_backbone
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


# ─────────────────────────────────────────────────────────────────────────────
# Classifier head builder
# ─────────────────────────────────────────────────────────────────────────────

def _make_head(in_features: int, num_classes: int, dropout: float = 0.4) -> nn.Sequential:
    """Simple head: BN → Dropout → Linear."""
    return nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Individual model builders
# ─────────────────────────────────────────────────────────────────────────────

def _build_densenet121(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model   = models.densenet121(weights=weights)
    in_f    = model.classifier.in_features          # 1024
    model.classifier = _make_head(in_f, num_classes)
    return model


def _build_mobilenetv2(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
    model   = models.mobilenet_v2(weights=weights)
    in_f    = model.classifier[1].in_features       # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        _make_head(in_f, num_classes, dropout=0.0),
    )
    return model


def _build_efficientnet_b0(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model   = models.efficientnet_b0(weights=weights)
    in_f    = model.classifier[1].in_features       # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        _make_head(in_f, num_classes, dropout=0.0),
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

SUPPORTED = {
    "densenet121":    _build_densenet121,
    "mobilenetv2":    _build_mobilenetv2,
    "efficientnet_b0": _build_efficientnet_b0,
}


def get_dermasense_model(
    name: str,
    num_classes: int = 7,
    pretrained: bool = True,
) -> nn.Module:
    """
    Return one of the three DermaSense architectures.

    Parameters
    ----------
    name        : 'densenet121' | 'mobilenetv2' | 'efficientnet_b0'
    num_classes : number of output classes (7 for HAM10000)
    pretrained  : load ImageNet weights for the backbone
    """
    key = name.lower().replace("-", "_")
    if key not in SUPPORTED:
        raise ValueError(
            f"Unknown model '{name}'. Choose from: {list(SUPPORTED)}"
        )
    return SUPPORTED[key](num_classes, pretrained)


# ─────────────────────────────────────────────────────────────────────────────
# Two-stage fine-tuning helpers
# ─────────────────────────────────────────────────────────────────────────────

def _classifier_modules(model: nn.Module, name: str) -> list[nn.Module]:
    """Return the classifier sub-module(s) that should be trained in Stage 1."""
    n = name.lower().replace("-", "_")
    if n == "densenet121":
        return [model.classifier]
    if n == "mobilenetv2":
        return [model.classifier]
    if n == "efficientnet_b0":
        return [model.classifier]
    raise ValueError(f"Unknown model '{name}'")


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    """
    Freeze all parameters except the classification head.
    Call this before Stage 1 training.
    """
    # Freeze everything
    for p in model.parameters():
        p.requires_grad = False
    # Unfreeze head
    for module in _classifier_modules(model, model_name):
        for p in module.parameters():
            p.requires_grad = True


def unfreeze_backbone(model: nn.Module) -> None:
    """Unfreeze all parameters for Stage 2 full fine-tuning."""
    for p in model.parameters():
        p.requires_grad = True


def get_param_groups(
    model: nn.Module,
    model_name: str,
    head_lr: float,
    backbone_lr: float,
) -> list[dict]:
    """
    Return two parameter groups:
      • backbone – lower lr for pretrained weights
      • head     – higher lr for randomly initialised head
    """
    head_params     = set()
    for m in _classifier_modules(model, model_name):
        for p in m.parameters():
            head_params.add(id(p))

    backbone_params = [p for p in model.parameters() if id(p) not in head_params]
    head_params_l   = [p for p in model.parameters() if id(p) in head_params]

    return [
        {"params": backbone_params, "lr": backbone_lr},
        {"params": head_params_l,   "lr": head_lr},
    ]
