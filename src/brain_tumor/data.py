from __future__ import annotations

from pathlib import Path

import tensorflow as tf
from tensorflow import keras


def _class_directories(directory: Path) -> list[str]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset split directory does not exist: {directory}")
    classes = sorted(path.name for path in directory.iterdir() if path.is_dir())
    if not classes:
        raise ValueError(f"No class subdirectories found in {directory}")
    return classes


def load_datasets(
    data_dir: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Load train/val/test image folders with one consistent class ordering."""
    root = Path(data_dir)
    train_dir, val_dir, test_dir = root / "train", root / "val", root / "test"
    class_names = _class_directories(train_dir)
    for split_dir in (val_dir, test_dir):
        split_classes = _class_directories(split_dir)
        if split_classes != class_names:
            raise ValueError(
                f"Class folders in {split_dir} must match train: {class_names}; "
                f"found {split_classes}"
            )

    def load_split(directory: Path, shuffle: bool) -> tf.data.Dataset:
        return keras.utils.image_dataset_from_directory(
            directory,
            labels="inferred",
            label_mode="int",
            class_names=class_names,
            image_size=(image_size, image_size),
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed if shuffle else None,
        )

    train_ds = load_split(train_dir, shuffle=True)
    val_ds = load_split(val_dir, shuffle=False)
    test_ds = load_split(test_dir, shuffle=False)
    autotune = tf.data.AUTOTUNE
    return (
        train_ds.prefetch(autotune),
        val_ds.prefetch(autotune),
        test_ds.prefetch(autotune),
        class_names,
    )
