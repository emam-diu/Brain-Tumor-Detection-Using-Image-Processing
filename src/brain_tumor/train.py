from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from .data import load_datasets
from .models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a transfer-learning MRI image classifier.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Contains train/, val/, and test/ folders")
    parser.add_argument("--model", choices=["efficientnetb0", "inceptionv3", "mobilenetv2", "resnet50"], default="efficientnetb0")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20, help="Head-training epochs")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-layers", type=int, default=0, help="Unfreeze this many final backbone layers")
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.image_size < 32 or args.batch_size < 1 or args.epochs < 1:
        raise SystemExit("image-size must be >= 32; batch-size and epochs must be positive")
    if args.fine_tune_layers < 0 or args.fine_tune_epochs < 1:
        raise SystemExit("fine-tune-layers must be >= 0 and fine-tune-epochs must be positive")

    keras.utils.set_random_seed(args.seed)
    train_ds, val_ds, _, class_names = load_datasets(
        args.data_dir, image_size=args.image_size, batch_size=args.batch_size, seed=args.seed
    )
    model, backbone = build_model(
        args.model,
        num_classes=len(class_names),
        image_size=args.image_size,
        weights=None if args.weights == "none" else args.weights,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    if args.fine_tune_layers:
        if args.fine_tune_layers > len(backbone.layers):
            raise SystemExit(
                f"fine-tune-layers ({args.fine_tune_layers}) exceeds backbone size ({len(backbone.layers)})"
            )
        backbone.trainable = True
        for layer in backbone.layers[:-args.fine_tune_layers]:
            layer.trainable = False
        # Keep BatchNormalization statistics fixed for small medical-image datasets.
        for layer in backbone.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=args.fine_tune_learning_rate),
            loss=keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )
        fine_tune_callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-8),
        ]
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=fine_tune_callbacks,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.output_dir / "model.keras")
    with (args.output_dir / "classes.json").open("w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=2)
        file.write("\n")
    print(f"Saved model and class labels to {args.output_dir}")


if __name__ == "__main__":
    main()
