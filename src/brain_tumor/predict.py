from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow import keras

# Import registers the custom ResNet preprocessing layer before model deserialization.
from . import models as _models  # noqa: F401


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict the model's class scores for one MRI image.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True, help="classes.json saved during training")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(args.image)
    with args.classes.open(encoding="utf-8") as file:
        class_names = json.load(file)
    model = keras.models.load_model(args.model)
    image = keras.utils.load_img(args.image, target_size=(args.image_size, args.image_size), color_mode="rgb")
    batch = np.expand_dims(keras.utils.img_to_array(image), axis=0)
    scores = model.predict(batch, verbose=0)[0]
    if len(scores) != len(class_names):
        raise ValueError("Number of model outputs does not match classes.json")
    for index in np.argsort(scores)[::-1][: max(1, min(args.top_k, len(class_names)))]:
        print(f"{class_names[index]}: {scores[index]:.4f}")


if __name__ == "__main__":
    main()
