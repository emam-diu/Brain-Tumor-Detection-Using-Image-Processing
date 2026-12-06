from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow import keras

# Import registers the custom ResNet preprocessing layer before model deserialization.
from . import models as _models  # noqa: F401
from .data import load_datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained classifier on a held-out test split.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True, help="classes.json saved during training")
    parser.add_argument("--test-dir", type=Path, required=True, help="Test split with one folder per class")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.classes.open(encoding="utf-8") as file:
        class_names = json.load(file)
    test_ds, loaded_names = _load_test(args.test_dir, class_names, args.image_size, args.batch_size)
    model = keras.models.load_model(args.model)
    if model.output_shape[-1] != len(class_names):
        raise ValueError("Number of model outputs does not match classes.json")

    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    probabilities = model.predict(test_ds, verbose=0)
    y_pred = probabilities.argmax(axis=1)
    print(f"Test accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, labels=range(len(loaded_names)), target_names=loaded_names, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_true, y_pred, labels=range(len(loaded_names))))


def _load_test(
    test_dir: Path, class_names: list[str], image_size: int, batch_size: int
):
    from .data import _class_directories

    actual_names = _class_directories(test_dir)
    if actual_names != class_names:
        raise ValueError(f"Test classes {actual_names} do not match model classes {class_names}")
    ds = keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        shuffle=False,
    ).prefetch(keras.backend.tf.data.AUTOTUNE if hasattr(keras.backend, "tf") else -1)
    # Dataset prefetch uses TensorFlow's AUTOTUNE sentinel; avoid depending on backend internals.
    return ds, class_names


if __name__ == "__main__":
    main()
