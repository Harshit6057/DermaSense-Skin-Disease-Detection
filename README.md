# DermaSense – Skin Lesion Classification on HAM10000

Ensemble deep learning system targeting **>90% accuracy** on the HAM10000 dermoscopy dataset using three pretrained CNNs and probability-averaging ensemble.

## Models

| Model | Backbone | Params | ImageNet Acc |
|---|---|---|---|
| DenseNet121 | DenseNet-121 | 7M | 74.4% |
| MobileNetV2 | MobileNet-V2 | 3.4M | 71.9% |
| EfficientNetB0 | EfficientNet-B0 | 5.3M | 77.7% |
| **Ensemble** | Probability avg | — | — |

## Dataset

HAM10000 (Human Against Machine with 10000 training images) – 7 skin lesion classes:

| Code | Name | Count |
|---|---|---|
| nv | Melanocytic nevi | 6705 |
| mel | Melanoma | 1113 |
| bkl | Benign keratosis | 1099 |
| bcc | Basal cell carcinoma | 514 |
| akiec | Actinic keratosis | 327 |
| vasc | Vascular lesions | 142 |
| df | Dermatofibroma | 115 |

## Project Structure

```
├── data/
│   ├── raw/                    # Original HAM10000 images + metadata
│   └── splits/                 # Created by prepare_data.py
│       ├── train/              # ImageFolder structure
│       ├── val/
│       └── test/
├── outputs/                    # Checkpoints + metrics + figures
│   ├── densenet121/
│   ├── mobilenetv2/
│   ├── efficientnet_b0/
│   └── figures/
├── src/
│   ├── prepare_data.py         # Split dataset (lesion-level, no leakage)
│   ├── transforms.py           # Augmentation pipeline
│   ├── dermasense_models.py    # Model builders + fine-tuning helpers
│   ├── dermasense_train.py     # Two-stage training script
│   ├── dermasense_ensemble.py  # Ensemble evaluation
│   ├── dermasense_plot.py      # All figures for report
│   └── dermasense_gradcam.py   # Grad-CAM visualisations
├── run_dermasense.py           # Full pipeline runner
└── requirements.txt
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (prepare → train all 3 → ensemble → plots → Grad-CAM)
python run_dermasense.py

# 3. Skip data prep if already done
python run_dermasense.py --skip_prep

# 4. Train a single model
python src/dermasense_train.py --model densenet121

# 5. Evaluate ensemble on test set
python src/dermasense_ensemble.py --split test

# 6. Generate all figures
python src/dermasense_plot.py --split test

# 7. Grad-CAM visualisations
python src/dermasense_gradcam.py --model ensemble --n_samples 16
```

## Pipeline Details

### Step 1 – Data Preparation (`prepare_data.py`)

- Splits by **lesion_id** (not image_id) to prevent data leakage
- Stratified 80% train / 10% val / 10% test
- **Oversamples minority classes** in the training set to the second-largest class count, preventing bias toward `nv`
- Writes an ImageFolder directory tree to `data/splits/`

### Step 2 – Training (`dermasense_train.py`)

Two-stage fine-tuning per model:

**Stage 1 – Head warm-up (10 epochs)**
- Backbone frozen, only the classification head is trained
- Head LR: `1e-3`
- Avoids disturbing pretrained features before the head is initialised

**Stage 2 – Full fine-tune (40 epochs)**
- All layers unfrozen with differential learning rates
- Backbone LR: `1e-4`, Head LR: `5e-4`
- Cosine-annealing scheduler
- Class-weighted cross-entropy loss
- AMP (mixed precision) on CUDA
- Gradient clipping (max norm 1.0)
- Early stopping on validation weighted-F1 (patience=10)

### Step 3 – Ensemble (`dermasense_ensemble.py`)

Arithmetic mean of softmax probabilities from all three models. Reported metrics: accuracy, weighted F1, macro ROC-AUC, ECE.

### Step 4 – Plots (`dermasense_plot.py`)

- Class distribution bar chart
- Training curves (loss / accuracy / weighted-F1)
- Confusion matrices per model + ensemble
- Per-class ROC curves (ensemble)
- Accuracy comparison bar chart

### Step 5 – Grad-CAM (`dermasense_gradcam.py`)

Generates activation heatmaps overlaid on dermoscopy images to interpret model decisions.

## Preprocessing / Augmentation

| Transform | Training | Val/Test |
|---|---|---|
| Resize | 258×258 | 224×224 |
| RandomCrop 224 | ✓ | — |
| RandomHorizontalFlip | ✓ | — |
| RandomVerticalFlip | ✓ | — |
| RandomRotation ±180° | ✓ | — |
| ColorJitter | ✓ | — |
| RandomGrayscale (5%) | ✓ | — |
| GaussianBlur | ✓ | — |
| RandomErasing (30%) | ✓ | — |
| Normalize (ImageNet) | ✓ | ✓ |

## Expected Results

| Model | Val Accuracy | Val Weighted F1 |
|---|---|---|
| DenseNet121 | ~88–91% | ~87–90% |
| MobileNetV2 | ~85–88% | ~84–87% |
| EfficientNetB0 | ~88–91% | ~87–90% |
| **Ensemble** | **>90%** | **>89%** |

Results depend on hardware, random seed, and exact PyTorch version.
