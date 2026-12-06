# Brain Tumor Classification from MRI Images

A research/educational starter implementation for multi-class brain-tumor classification from MRI images using transfer learning with EfficientNetB0, InceptionV3, MobileNetV2, or ResNet50.

> **Important:** This repository is not a medical device and is not intended for diagnosis, treatment, or clinical decision-making. Model outputs are experimental and must not be used as a substitute for review by a qualified medical professional. Performance depends on dataset quality, labeling, and external validation.

## Project layout

```text
.
├── data/                         # Your local dataset (not tracked by Git)
│   ├── train/<class_name>/
│   ├── val/<class_name>/
│   └── test/<class_name>/
├── artifacts/                    # Trained model and labels (not tracked by Git)
├── src/brain_tumor/
│   ├── data.py                   # Dataset validation/loading
│   ├── models.py                 # Transfer-learning architectures
│   ├── train.py                  # Training and optional fine-tuning
│   ├── evaluate.py               # Test metrics and classification report
│   └── predict.py                # Single-image inference
├── .gitignore
├── pyproject.toml
└── README.md
```

## Setup

Python 3.10–3.12 is recommended. A TensorFlow-compatible installation may depend on your operating system and hardware; see the [TensorFlow installation guide](https://www.tensorflow.org/install).

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

## Prepare the dataset

Organize images into class-named subdirectories. The class folder names must be identical across all three splits. The training split determines the class order, and validation/test images are loaded using that same order.

```text
data/
├── train/
│   ├── glioma/       image1.jpg ...
│   ├── meningioma/
│   ├── no_tumor/
│   └── pituitary/
├── val/
│   ├── glioma/
│   ├── meningioma/
│   ├── no_tumor/
│   └── pituitary/
└── test/
    ├── glioma/
    ├── meningioma/
    ├── no_tumor/
    └── pituitary/
```

Use the class names and split proportions appropriate to your thesis dataset. Keep patient-level separation between train, validation, and test sets to reduce data leakage. Dataset images are not included; only use data you are authorized to process.

## Train

From the repository root:

```bash
python -m brain_tumor.train \
  --data-dir data \
  --model efficientnetb0 \
  --epochs 20 \
  --batch-size 32 \
  --image-size 224 \
  --output-dir artifacts/efficientnetb0
```

Supported models: `efficientnetb0`, `inceptionv3`, `mobilenetv2`, and `resnet50`. ImageNet weights are used by default. To train without downloading pretrained weights, pass `--weights none`.

Optional fine-tuning unfreezes only the final backbone layers after the classifier head has been trained:

```bash
python -m brain_tumor.train --data-dir data --model resnet50 \
  --epochs 15 --fine-tune-layers 30 --fine-tune-epochs 5 \
  --output-dir artifacts/resnet50
```

The output directory contains `model.keras` and `classes.json`.

## Evaluate

```bash
python -m brain_tumor.evaluate \
  --model artifacts/efficientnetb0/model.keras \
  --classes artifacts/efficientnetb0/classes.json \
  --test-dir data/test
```

The command prints test accuracy, a per-class precision/recall/F1 report, and a confusion matrix. Evaluate only once on a held-out test set after model and hyperparameter choices are finalized.

## Predict one image

```bash
python -m brain_tumor.predict \
  --model artifacts/efficientnetb0/model.keras \
  --classes artifacts/efficientnetb0/classes.json \
  --image path/to/mri_image.jpg
```

The command reports the model's ranked class probabilities. They are model scores, not calibrated clinical probabilities.

## Reproducibility and limitations

- Set `--seed` to make dataset shuffling reproducible; some GPU operations may remain nondeterministic.
- Record dataset provenance, patient-level split methodology, preprocessing, model settings, and software/hardware versions in your thesis.
- Report class-wise metrics and consider external validation, class imbalance, data leakage, and subgroup performance.
- ImageNet transfer learning is an experimental baseline. It does not establish clinical validity or generalization to scanners, institutions, or populations absent from training data.
