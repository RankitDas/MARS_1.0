"""
losses.py
=========
Phase 4 - the loss functions used to train the U-Net.

Why not plain cross-entropy?
----------------------------
Phase 1 measured the class distribution of the training split:

======================  =========  =========================
class                   share of annotated pixels
======================  =========  =========================
soil                    93.20 %
bedrock                  1.34 %
sand                     5.05 %
big rock                 0.41 %
======================  =========  =========================

A network trained with an unweighted cross-entropy reaches a very high pixel
accuracy by predicting "soil" everywhere - and it would then be completely
useless for the one job that matters on Mars: spotting a boulder before the
rover drives into it.

This module therefore provides

* :class:`MaskedCategoricalCrossentropy` - cross-entropy that **ignores** the
  NULL pixels (255, which are 44.6 % of every mask) and can apply
  per-class weights;
* :class:`DiceLoss` - a soft Dice loss computed **only over labelled pixels**
  and averaged over the classes that are actually present, so a class that is
  missing from a batch cannot destabilise the loss;
* :class:`CombinedLoss` - a weighted sum of the two, which is what the
  training script uses (0.5 CE + 0.5 Dice by default).

All three are ordinary ``tf.keras.losses.Loss`` objects, so they can be
compiled into a model and serialised with it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import IGNORE_INDEX, NUM_CLASSES  # noqa: E402

EPSILON = 1e-7


def _tf():
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "TensorFlow is required for the loss functions.\n"
            "Install it with:  pip install tensorflow\n"
            f"(original error: {exc})"
        )
    return tf


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def one_hot_targets(y_true, num_classes: int, ignore_index: int):
    """Turn an integer mask into a one-hot tensor, ignoring ``ignore_index``.

    ``y_true`` may have shape ``(B, H, W)`` or ``(B, H, W, 1)``.  The returned
    tensor has shape ``(B, H, W, C)`` and dtype ``float32``; ignored pixels are
    all-zero.
    """
    tf = _tf()
    y_true = tf.convert_to_tensor(y_true)
    y_true = tf.squeeze(y_true, axis=-1) if y_true.shape.rank == 4 else y_true
    y_true = tf.cast(y_true, tf.int32)
    valid = tf.cast(tf.not_equal(y_true, ignore_index), tf.float32)
    safe = tf.where(valid > 0, y_true, tf.zeros_like(y_true))
    one_hot = tf.one_hot(safe, num_classes, dtype=tf.float32)
    return one_hot * tf.expand_dims(valid, -1), valid


def dice_coefficient(y_true, y_pred, num_classes: int = NUM_CLASSES,
                     ignore_index: int = IGNORE_INDEX,
                     from_logits: bool = False) -> "tf.Tensor":
    """Soft Dice coefficient per class, ignoring the NULL pixels.

    Returns a tensor of shape ``(batch, num_classes)``.
    """
    tf = _tf()
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    if from_logits:
        y_pred = tf.nn.softmax(y_pred, axis=-1)

    if y_true.shape.rank == 4 and y_true.shape[-1] == 1:
        y_true = tf.squeeze(y_true, axis=-1)

    valid = tf.cast(tf.not_equal(y_true, float(ignore_index)), tf.float32)
    safe_true = tf.where(valid > 0, y_true, tf.zeros_like(y_true))
    one_hot = tf.one_hot(tf.cast(safe_true, tf.int32), num_classes, dtype=tf.float32)
    one_hot = one_hot * tf.expand_dims(valid, -1)
    y_pred = y_pred * tf.expand_dims(valid, -1)

    intersection = tf.reduce_sum(one_hot * y_pred, axis=(1, 2))
    denominator = tf.reduce_sum(one_hot, axis=(1, 2)) + tf.reduce_sum(y_pred, axis=(1, 2))
    dice = (2.0 * intersection + EPSILON) / (denominator + EPSILON)
    return dice


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
class MaskedCategoricalCrossentropy:
    """Factory that returns a serialisable cross-entropy loss.

    The class itself is implemented as a plain function so that it can be
    pickled/serialised without dragging in custom-object machinery, but the
    returned object is a real ``tf.keras.losses.Loss`` instance.

    Parameters
    ----------
    class_weights:
        Optional mapping ``class_id -> weight`` (the 4 terrain classes).
    ignore_index:
        Label value that must not contribute to the loss (255 = NULL).
    """

    def __new__(cls, class_weights: Optional[Dict[int, float]] = None,
                ignore_index: int = IGNORE_INDEX,
                from_logits: bool = False,
                name: str = "masked_categorical_crossentropy"):
        tf = _tf()
        weights = None
        if class_weights:
            weights = [float(class_weights.get(i, 1.0)) for i in range(NUM_CLASSES)]

        class _Loss(tf.keras.losses.Loss):
            def __init__(self):
                super().__init__(name=name)
                self.class_weights = weights
                self.ignore_index = int(ignore_index)
                self.from_logits = bool(from_logits)

            def call(self, y_true, y_pred):
                y_true = tf.cast(y_true, tf.int32)
                if y_true.shape.rank == 4:
                    y_true = tf.squeeze(y_true, axis=-1)
                valid = tf.cast(tf.not_equal(y_true, self.ignore_index), tf.float32)
                safe_true = tf.where(valid > 0, y_true, tf.zeros_like(y_true))

                if self.from_logits:
                    log_probs = tf.nn.log_softmax(y_pred, axis=-1)
                else:
                    log_probs = tf.math.log(tf.clip_by_value(y_pred, EPSILON, 1.0))

                one_hot = tf.one_hot(safe_true, NUM_CLASSES, dtype=tf.float32)
                nll = -tf.reduce_sum(one_hot * log_probs, axis=-1)

                if self.class_weights is not None:
                    weight = tf.reduce_sum(
                        one_hot * tf.constant(self.class_weights, tf.float32), axis=-1)
                    nll = nll * weight

                return nll * valid

            def get_config(self):
                config = super().get_config()
                config.update({
                    "class_weights": self.class_weights,
                    "ignore_index": self.ignore_index,
                    "from_logits": self.from_logits,
                })
                return config

        return _Loss()


class DiceLoss:
    """Factory for the masked soft Dice loss.

    Only classes that are present in the ground truth **and** predicted
    contribute to the average, so a batch without a single "big rock" pixel
    does not push the model towards a wrong solution for that class.
    """

    def __new__(cls, num_classes: int = NUM_CLASSES,
                ignore_index: int = IGNORE_INDEX,
                from_logits: bool = False,
                smooth: float = EPSILON,
                name: str = "dice_loss"):
        tf = _tf()

        class _Loss(tf.keras.losses.Loss):
            def __init__(self):
                super().__init__(name=name)
                self.num_classes = int(num_classes)
                self.ignore_index = int(ignore_index)
                self.from_logits = bool(from_logits)
                self.smooth = float(smooth)

            def call(self, y_true, y_pred):
                tf_y = tf.cast(y_true, tf.float32)
                if tf_y.shape.rank == 4:
                    tf_y = tf.squeeze(tf_y, axis=-1)
                valid = tf.cast(tf.not_equal(tf_y, float(self.ignore_index)), tf.float32)
                safe_true = tf.where(valid > 0, tf_y, tf.zeros_like(tf_y))
                one_hot = tf.one_hot(tf.cast(safe_true, tf.int32), self.num_classes,
                                     dtype=tf.float32) * tf.expand_dims(valid, -1)

                if self.from_logits:
                    probs = tf.nn.softmax(y_pred, axis=-1)
                else:
                    probs = y_pred

                dice = dice_coefficient(
                    y_true, y_pred,
                    num_classes=self.num_classes,
                    ignore_index=self.ignore_index,
                    from_logits=self.from_logits,
                )

                # A class is "active" when it occurs in the target or is
                # predicted with a non-negligible probability.
                target_presence = tf.reduce_sum(one_hot, axis=(1, 2))
                pred_presence = tf.reduce_max(probs, axis=(1, 2))
                active = tf.cast(
                    tf.logical_or(target_presence > 0, pred_presence > 1e-3),
                    tf.float32,
                )
                denominator = tf.reduce_sum(active, axis=-1)
                loss = 1.0 - tf.reduce_sum(dice * active, axis=-1) / (denominator + 1e-7)
                return loss

            def get_config(self):
                config = super().get_config()
                config.update({
                    "num_classes": self.num_classes,
                    "ignore_index": self.ignore_index,
                    "from_logits": self.from_logits,
                    "smooth": self.smooth,
                })
                return config

        return _Loss()


class CombinedLoss:
    """Weighted sum of the cross-entropy and the Dice loss.

    ``total = ce_weight * CE + dice_weight * Dice``
    """

    def __new__(cls, class_weights: Optional[Dict[int, float]] = None,
                ce_weight: float = 0.5,
                dice_weight: float = 0.5,
                ignore_index: int = IGNORE_INDEX,
                name: str = "combined_loss"):
        tf = _tf()
        ce = MaskedCategoricalCrossentropy(class_weights=class_weights,
                                           ignore_index=ignore_index)
        dice = DiceLoss(ignore_index=ignore_index)
        total = float(ce_weight) + float(dice_weight)
        if total <= 0:
            raise ValueError("ce_weight + dice_weight must be > 0")
        ce_weight = float(ce_weight) / total
        dice_weight = float(dice_weight) / total

        class _Loss(tf.keras.losses.Loss):
            def __init__(self):
                super().__init__(name=name)
                self.ce = ce
                self.dice = dice
                self.ce_weight = ce_weight
                self.dice_weight = dice_weight

            def call(self, y_true, y_pred):
                return (self.ce_weight * self.ce(y_true, y_pred)
                        + self.dice_weight * self.dice(y_true, y_pred))

            def get_config(self):
                config = super().get_config()
                config.update({
                    "ce_weight": self.ce_weight,
                    "dice_weight": self.dice_weight,
                    "ignore_index": int(ignore_index),
                })
                return config

        return _Loss()


# ---------------------------------------------------------------------------
# Class-weight helpers
# ---------------------------------------------------------------------------
def weights_from_counts(counts: Sequence[int], num_classes: int = NUM_CLASSES,
                        power: float = 0.5) -> Dict[int, float]:
    """Inverse-frequency (optionally softened) class weights.

    ``power=1.0`` gives the classic ``1 / frequency`` weighting,
    ``power=0.5`` (the default) gives the softer ``1 / sqrt(frequency)``
    weighting, which is more stable when a class is extremely rare.
    """
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return {i: 1.0 for i in range(num_classes)}
    freq = np.maximum(counts / total, 1e-12)
    raw = 1.0 / np.power(freq, power)
    raw = raw * (num_classes / raw.sum())
    return {i: float(raw[i]) for i in range(num_classes)}


def load_class_weights(report_path: Path) -> Dict[int, float]:
    """Read the class weights that Phase 2 measured and stored.

    Falls back to a uniform weighting when the report is missing.
    """
    report_path = Path(report_path)
    if not report_path.exists():
        return {i: 1.0 for i in range(NUM_CLASSES)}
    import json

    data = json.loads(report_path.read_text(encoding="utf-8"))
    weights = data.get("class_weights", {}).get("weights")
    if not weights:
        return {i: 1.0 for i in range(NUM_CLASSES)}
    return {i: float(weights[i]) for i in range(min(NUM_CLASSES, len(weights)))}


if __name__ == "__main__":  # pragma: no cover
    print("AI4Mars loss functions")
    print("-" * 50)
    print("MaskedCategoricalCrossentropy  - ignores 255, optional class weights")
    print("DiceLoss                       - masked soft Dice, present classes only")
    print("CombinedLoss                   - 0.5 * CE + 0.5 * Dice by default")
