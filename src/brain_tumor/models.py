from __future__ import annotations

import tensorflow as tf
from tensorflow import keras


@keras.utils.register_keras_serializable(package="brain_tumor")
class ResNetPreprocess(keras.layers.Layer):
    """Convert RGB [0, 255] images to the preprocessing used by ResNet50."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        bgr = tf.reverse(inputs, axis=[-1])
        mean = tf.constant([103.939, 116.779, 123.68], dtype=bgr.dtype)
        return bgr - mean


def build_model(
    architecture: str,
    num_classes: int,
    image_size: int = 224,
    weights: str | None = "imagenet",
) -> tuple[keras.Model, keras.Model]:
    """Build a transfer-learning classifier and return it with its backbone."""
    applications = {
        "efficientnetb0": keras.applications.EfficientNetB0,
        "inceptionv3": keras.applications.InceptionV3,
        "mobilenetv2": keras.applications.MobileNetV2,
        "resnet50": keras.applications.ResNet50,
    }
    key = architecture.lower()
    if key not in applications:
        raise ValueError(f"Unsupported model {architecture!r}; choose from {sorted(applications)}")
    if key == "inceptionv3" and image_size < 75:
        raise ValueError("InceptionV3 requires an image size of at least 75 pixels")

    inputs = keras.Input(shape=(image_size, image_size, 3), name="mri_image")
    augmented = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(0.05),
        ],
        name="augmentation",
    )(inputs)

    if key == "resnet50":
        processed = ResNetPreprocess(name="resnet_preprocess")(augmented)
    elif key in {"inceptionv3", "mobilenetv2"}:
        processed = keras.layers.Rescaling(1.0 / 127.5, offset=-1, name="preprocess")(augmented)
    else:
        # EfficientNet includes its own input rescaling in the application model.
        processed = augmented

    backbone_kwargs = {"include_top": False, "weights": weights, "input_tensor": processed}
    if key != "inceptionv3":
        backbone_kwargs["input_shape"] = (image_size, image_size, 3)
    backbone = applications[key](**backbone_kwargs)
    backbone.trainable = False

    features = keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(backbone.output)
    features = keras.layers.Dropout(0.3, name="dropout")(features)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(features)
    return keras.Model(inputs=inputs, outputs=outputs, name=f"{key}_classifier"), backbone
