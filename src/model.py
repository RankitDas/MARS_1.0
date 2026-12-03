"""
model.py
========
Phase 3 - the U-Net semantic-segmentation architecture.

The architecture is the classic **U-Net** (Ronneberger et al., 2015) with two
additions that are standard practice for small, highly imbalanced datasets
like AI4Mars:

1. **Batch normalisation** after every convolution.  With only 268 training
   frames, the input statistics are far from Gaussian; BatchNorm stabilises the
   activations and allows a higher learning rate.
2. **Attention gates** on the skip connections (Oktay et al., 2018).  The
   encoder features of the deepest levels are dominated by irrelevant context
   (sky, distant terrain, the rover).  An attention gate lets the decoder
   decide *which* encoder features to import, which helps precisely with the
   rare "big rock" class.

Everything about the network is described by :class:`UNetConfig`, so the
architecture, the training script, the evaluation script and the Streamlit
app are guaranteed to agree - the app rebuilds the network from the config
stored next to the checkpoint instead of guessing.

Shape contract
--------------
* input  : ``(batch, H, W, 3)`` float32 in ``[0, 1]``
* output : ``(batch, H, W, 4)`` softmax probabilities for
            ``soil / bedrock / sand / big rock``

``H`` and ``W`` must be divisible by ``2 ** depth`` (16 for the default
4-level U-Net).
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import IGNORE_INDEX, NUM_CLASSES  # noqa: E402

DEFAULT_KERNEL_SIZE: int = 3
DEFAULT_BASE_FILTERS: int = 32
DEFAULT_DEPTH: int = 4


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class UNetConfig:
    """Every architectural choice of the network in one serialisable object."""

    input_channels: int = 3
    num_classes: int = NUM_CLASSES
    base_filters: int = DEFAULT_BASE_FILTERS
    depth: int = DEFAULT_DEPTH
    kernel_size: int = DEFAULT_KERNEL_SIZE
    filters_multiplier: int = 2
    batch_norm: bool = True
    dropout: float = 0.2
    attention: bool = True
    activation: str = "relu"
    output_activation: str = "softmax"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "UNetConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in dict(data).items() if k in known})

    # -- helpers ------------------------------------------------------------
    @property
    def size_divisor(self) -> int:
        """The input size must be a multiple of this."""
        return 2 ** self.depth

    def filter_sizes(self) -> List[int]:
        """Number of filters per encoder level (and mirrored decoder)."""
        return [self.base_filters * (self.filters_multiplier ** i)
                for i in range(self.depth + 1)]

    def validate(self, image_size: Optional[Tuple[int, int]] = None) -> None:
        if self.num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        if self.depth < 1:
            raise ValueError("depth must be >= 1")
        if self.base_filters < 4:
            raise ValueError("base_filters must be >= 4")
        if not 0.0 <= self.dropout < 0.9:
            raise ValueError("dropout must be in [0, 0.9)")
        if image_size is not None:
            for value in image_size:
                if value % self.size_divisor != 0:
                    raise ValueError(
                        f"image size {image_size} must be divisible by "
                        f"{self.size_divisor} (2 ** depth)"
                    )


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def _keras():
    """Import Keras lazily so the module can be inspected without TensorFlow."""
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "TensorFlow is required to build the model.\n"
            "Install it with:  pip install tensorflow\n"
            f"(original error: {exc})"
        )
    return tf


def conv_block(filters: int, kernel_size: int = DEFAULT_KERNEL_SIZE,
               batch_norm: bool = True, dropout: float = 0.0,
               activation: str = "relu", name: Optional[str] = None):
    """Two stacked convolutions - the classic U-Net block.

    ``Conv2D -> (BatchNorm) -> ReLU -> (Dropout) -> Conv2D -> (BatchNorm) -> ReLU``
    """
    tf = _keras()
    layers = []
    for i in range(2):
        layers.append(tf.keras.layers.Conv2D(
            filters,
            kernel_size,
            padding="same",
            use_bias=not batch_norm,
            name=None if name is None else f"{name}_conv{i + 1}",
        ))
        if batch_norm:
            layers.append(tf.keras.layers.BatchNormalization(
                name=None if name is None else f"{name}_bn{i + 1}"))
        layers.append(tf.keras.layers.Activation(
            activation, name=None if name is None else f"{name}_act{i + 1}"))
        if dropout > 0:
            layers.append(tf.keras.layers.Dropout(
                dropout, name=None if name is None else f"{name}_drop{i + 1}"))
    return layers


def attention_gate(gates: "tf.Tensor", x: "tf.Tensor",
                   inter_filters: int, name: str):
    """Attention gate (Oktay et al., 2018).

    The gate learns a soft attention map from the *coarser* decoder feature
    ``gates`` and uses it to re-weight the *finer* encoder feature ``x``
    before the skip connection is concatenated.
    """
    tf = _keras()
    theta = tf.keras.layers.Conv2D(inter_filters, 1, padding="same", use_bias=False)(gates)
    theta = tf.keras.layers.BatchNormalization()(theta)
    phi = tf.keras.layers.Conv2D(inter_filters, 1, padding="same", use_bias=False)(x)
    phi = tf.keras.layers.BatchNormalization()(phi)
    alpha = tf.keras.layers.Add()([theta, phi])
    alpha = tf.keras.layers.Activation("relu")(alpha)
    alpha = tf.keras.layers.Conv2D(1, 1, padding="same", use_bias=False)(alpha)
    alpha = tf.keras.layers.Activation("sigmoid")(alpha)
    return tf.keras.layers.Multiply(name=name)([x, alpha])


# ---------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------
def build_unet(config: Optional[UNetConfig] = None,
               input_size: Optional[Tuple[int, int]] = None):
    """Build the U-Net described by ``config``.

    Parameters
    ----------
    config:
        Architecture description.  Defaults to :class:`UNetConfig`.
    input_size:
        ``(width, height)`` of the input images.  ``None`` means "any size
        that is a multiple of ``2 ** depth``" - Keras will then build a fully
        convolutional model that accepts any such resolution.
    """
    tf = _keras()
    config = config or UNetConfig()
    if input_size is not None:
        config.validate((input_size[1], input_size[0]))

    filters = config.filter_sizes()
    kernel = config.kernel_size

    if input_size is None:
        input_layer = tf.keras.layers.Input(shape=(None, None, config.input_channels))
    else:
        input_layer = tf.keras.layers.Input(
            shape=(input_size[1], input_size[0], config.input_channels))

    # ---- encoder ---------------------------------------------------------
    skips: List["tf.Tensor"] = []
    x = input_layer
    for level, n_filters in enumerate(filters[:-1]):
        block = conv_block(n_filters, kernel, config.batch_norm,
                           config.dropout, config.activation,
                           name=f"enc{level + 1}")
        for layer in block:
            x = layer(x)
        skips.append(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), padding="same",
                                         name=f"pool{level + 1}")(x)

    # ---- bottleneck ------------------------------------------------------
    for layer in conv_block(filters[-1], kernel, config.batch_norm,
                            config.dropout, config.activation, name="bottleneck"):
        x = layer(x)

    # ---- decoder ---------------------------------------------------------
    for level in reversed(range(len(filters) - 1)):
        n_filters = filters[level]
        x = tf.keras.layers.UpSampling2D(size=(2, 2), name=f"up{level + 1}")(x)
        x = tf.keras.layers.Conv2D(n_filters, kernel, padding="same",
                                   use_bias=not config.batch_norm,
                                   name=f"up_conv{level + 1}")(x)
        if config.batch_norm:
            x = tf.keras.layers.BatchNormalization(name=f"up_bn{level + 1}")(x)
        x = tf.keras.layers.Activation(config.activation, name=f"up_act{level + 1}")(x)

        skip = skips[level]
        if config.attention:
            skip = attention_gate(x, skip, max(1, n_filters // 2),
                                  name=f"att{level + 1}")
        x = tf.keras.layers.Concatenate(name=f"concat{level + 1}")([x, skip])

        for layer in conv_block(n_filters, kernel, config.batch_norm,
                                config.dropout, config.activation,
                                name=f"dec{level + 1}"):
            x = layer(x)

    # ---- output ----------------------------------------------------------
    outputs = tf.keras.layers.Conv2D(config.num_classes, 1, padding="same",
                                     name="output")(x)
    outputs = tf.keras.layers.Activation(config.output_activation,
                                          name="output_activation")(outputs)

    model = tf.keras.Model(inputs=input_layer, outputs=outputs,
                            name="unet_terrain_segmentation")
    return model


def build_model_from_dict(config_dict: Dict[str, object],
                          input_size: Optional[Tuple[int, int]] = None):
    """Rebuild a model from a serialised config (used by the app/evaluator)."""
    return build_unet(UNetConfig.from_dict(config_dict), input_size=input_size)


# ---------------------------------------------------------------------------
# Introspection helpers
# ---------------------------------------------------------------------------
def count_parameters(model) -> int:
    """Total number of trainable parameters."""
    return int(sum(np.prod(v.shape) for v in model.trainable_variables))


def describe_model(config: UNetConfig) -> str:
    """A short, printable description of the architecture (for the report)."""
    lines = [
        "U-Net configuration",
        "-" * 56,
        f"input channels   : {config.input_channels}",
        f"output classes   : {config.num_classes} "
        f"(soil / bedrock / sand / big rock, {IGNORE_INDEX} = ignore)",
        f"depth            : {config.depth} levels "
        f"(input size multiple of {config.size_divisor})",
        f"filters          : {config.filter_sizes()}",
        f"kernel size      : {config.kernel_size} x {config.kernel_size}",
        f"batch norm       : {config.batch_norm}",
        f"dropout          : {config.dropout}",
        f"attention gates  : {config.attention}",
        f"output activation: {config.output_activation}",
    ]
    return "\n".join(lines)


def model_summary(model) -> str:
    """Return the Keras summary as a string (works outside of notebooks)."""
    return model.summary(print_fn=lambda line: print(line))


if __name__ == "__main__":  # pragma: no cover
    cfg = UNetConfig()
    print(describe_model(cfg))
    net = build_unet(cfg, input_size=(256, 256))
    net.summary()
    print(f"Trainable parameters: {count_parameters(net):,}")
