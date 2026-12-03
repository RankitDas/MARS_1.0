"""
metrics.py
==========
Phase 4/5 - evaluation metrics that respect the NULL label.

The AI4Mars masks contain a lot of unlabelled pixels (44.6 % of the whole
mask).  A metric that counts them would be meaningless: predicting "soil"
everywhere would score ~93 % accuracy on the *labelled* pixels only, and
~50 % on the unlabelled ones.  Every metric in this module therefore works
on the **labelled pixels only** (value != 255).

The most important numbers for a rover planner are not the averages but the
rare class:

* **IoU / Dice for "big rock"** - how often a boulder is detected at all;
* **Recall for "big rock"** - of all the annotated boulders, how many did the
  model find?  A model that never predicts "big rock" has a perfect
  precision (there is nothing to be wrong about) and a recall of 0 %.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import CLASS_ID_TO_SHORT, IGNORE_INDEX, NUM_CLASSES  # noqa: E402

EPSILON = 1e-7


def _tf():
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "TensorFlow is required for the Keras metrics.\n"
            "Install it with:  pip install tensorflow\n"
            f"(original error: {exc})"
        )
    return tf


# ---------------------------------------------------------------------------
# NumPy implementation (used by the evaluation script and the tests)
# ---------------------------------------------------------------------------
def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     num_classes: int = NUM_CLASSES,
                     ignore_index: int = IGNORE_INDEX) -> np.ndarray:
    """Confusion matrix over the labelled pixels.

    Rows are the ground-truth classes, columns the predicted ones.  Pixels
    with a ground-truth value of ``ignore_index`` are skipped entirely.
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    keep = y_true != ignore_index
    y_true = y_true[keep].astype(np.int64)
    y_pred = y_pred[keep].astype(np.int64)
    # Predictions outside the class range would corrupt the matrix.
    in_range = (y_pred >= 0) & (y_pred < num_classes)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    if y_true.size:
        np.add.at(matrix, (y_true[in_range], y_pred[in_range]), 1)
    return matrix


def metrics_from_confusion(matrix: np.ndarray) -> Dict[str, object]:
    """Derive accuracy, per-class precision/recall/IoU/Dice from a confusion matrix."""
    matrix = np.asarray(matrix, dtype=np.float64)
    total = matrix.sum()
    correct = np.trace(matrix)
    per_class: Dict[str, Dict[str, float]] = {}
    for c in range(matrix.shape[0]):
        tp = float(matrix[c, c])
        fp = float(matrix[:, c].sum() - tp)
        fn = float(matrix[c, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        support = float(matrix[c, :].sum())
        per_class[str(c)] = {
            "class_id": c,
            "name": CLASS_ID_TO_SHORT.get(c, str(c)),
            "support_pixels": int(support),
            "precision": precision,
            "recall": recall,
            "iou": iou,
            "dice": dice,
        }

    ious = [per_class[str(c)]["iou"] for c in range(matrix.shape[0])]
    dices = [per_class[str(c)]["dice"] for c in range(matrix.shape[0])]
    # "mean IoU" only averages over classes that occur in the ground truth -
    # a class that is absent cannot be scored.
    present = [c for c in range(matrix.shape[0]) if matrix[c, :].sum() > 0]
    return {
        "pixel_accuracy": float(correct / total) if total > 0 else 0.0,
        "mean_iou": float(np.mean([ious[c] for c in present])) if present else 0.0,
        "mean_iou_all_classes": float(np.mean(ious)),
        "mean_dice": float(np.mean([dices[c] for c in present])) if present else 0.0,
        "per_class": per_class,
        "support_pixels": int(total),
    }


def evaluate_masks(y_true: np.ndarray, y_pred: np.ndarray,
                   num_classes: int = NUM_CLASSES,
                   ignore_index: int = IGNORE_INDEX) -> Dict[str, object]:
    """Convenience wrapper: confusion matrix + derived metrics."""
    matrix = confusion_matrix(y_true, y_pred, num_classes, ignore_index)
    result = metrics_from_confusion(matrix)
    result["confusion_matrix"] = matrix.tolist()
    return result


def format_metrics_table(result: Dict[str, object]) -> str:
    """Render the per-class metrics as a plain-text table."""
    lines = [f"{'class':<10} {'support':>12} {'precision':>10} {'recall':>9} "
             f"{'IoU':>8} {'Dice':>8}",
             "-" * 62]
    per_class = result.get("per_class", {})
    for key in sorted(per_class, key=lambda k: int(k)):
        row = per_class[key]
        lines.append(
            f"{row['name']:<10} {row['support_pixels']:>12,} "
            f"{row['precision'] * 100:>9.2f}% {row['recall'] * 100:>8.2f}% "
            f"{row['iou'] * 100:>7.2f}% {row['dice'] * 100:>7.2f}%"
        )
    lines.append("-" * 62)
    lines.append(f"{'pixel accuracy':<10} {result.get('pixel_accuracy', 0.0) * 100:>9.2f}%")
    lines.append(f"{'mean IoU':<10} {result.get('mean_iou', 0.0) * 100:>9.2f}%")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Keras metrics
# ---------------------------------------------------------------------------
def _keras_metric_base():
    tf = _tf()
    return tf.keras.metrics.Metric


def make_masked_accuracy(ignore_index: int = IGNORE_INDEX,
                         name: str = "masked_accuracy"):
    """Pixel accuracy over the labelled pixels only."""

    class MaskedAccuracy(_keras_metric_base()):
        def __init__(self):
            super().__init__(name=name)
            self.ignore_index = int(ignore_index)
            self.total = self.add_weight(shape=(), initializer="zeros", name="total")
            self.correct = self.add_weight(shape=(), initializer="zeros", name="correct")

        def update_state(self, y_true, y_pred, sample_weight=None):
            tf = _tf()
            y_true = tf.cast(y_true, tf.int32)
            if y_true.shape.rank == 4:
                y_true = tf.squeeze(y_true, axis=-1)
            valid = tf.cast(tf.not_equal(y_true, self.ignore_index), tf.float32)
            pred = tf.cast(tf.argmax(y_pred, axis=-1), tf.int32)
            hits = tf.cast(tf.equal(pred, y_true), tf.float32) * valid
            self.total.assign_add(tf.reduce_sum(valid))
            self.correct.assign_add(tf.reduce_sum(hits))

        def result(self):
            tf = _tf()
            return tf.math.divide_no_nan(self.correct, self.total)

        def reset_state(self):
            tf = _tf()
            self.total.assign(tf.zeros_like(self.total))
            self.correct.assign(tf.zeros_like(self.correct))

        def get_config(self):
            config = super().get_config()
            config.update({"ignore_index": self.ignore_index})
            return config

    return MaskedAccuracy()


def make_confusion_matrix_metric(num_classes: int = NUM_CLASSES,
                                 ignore_index: int = IGNORE_INDEX,
                                 name: str = "confusion_matrix"):
    """Accumulates the 4x4 confusion matrix over the whole epoch."""

    class ConfusionMatrixMetric(_keras_metric_base()):
        def __init__(self):
            super().__init__(name=name)
            self.num_classes = int(num_classes)
            self.ignore_index = int(ignore_index)
            self.matrix = self.add_weight(
                shape=(self.num_classes, self.num_classes),
                initializer="zeros", dtype="float32", name="matrix")

        def update_state(self, y_true, y_pred, sample_weight=None):
            tf = _tf()
            y_true = tf.cast(y_true, tf.int32)
            if y_true.shape.rank == 4:
                y_true = tf.squeeze(y_true, axis=-1)
            pred = tf.cast(tf.argmax(y_pred, axis=-1), tf.int32)
            valid = tf.logical_and(
                tf.not_equal(y_true, self.ignore_index),
                tf.logical_and(pred >= 0, pred < self.num_classes),
            )
            indices = tf.stack(
                [tf.boolean_mask(y_true, valid), tf.boolean_mask(pred, valid)],
                axis=1,
            )
            counts = tf.math.bincount(
                tf.cast(indices[:, 0] * self.num_classes + indices[:, 1], tf.int32),
                minlength=self.num_classes * self.num_classes,
            )
            self.matrix.assign_add(tf.reshape(
                tf.cast(counts, tf.float32), (self.num_classes, self.num_classes)))

        def result(self):
            return self.matrix

        def reset_state(self):
            tf = _tf()
            self.matrix.assign(tf.zeros_like(self.matrix))

        def get_config(self):
            config = super().get_config()
            config.update({"num_classes": self.num_classes,
                           "ignore_index": self.ignore_index})
            return config

    return ConfusionMatrixMetric()


def make_mean_iou(num_classes: int = NUM_CLASSES,
                  ignore_index: int = IGNORE_INDEX,
                  name: str = "mean_iou"):
    """Mean Intersection-over-Union over the labelled pixels.

    Classes that do not occur in the ground truth are excluded from the
    average (they cannot be scored), but classes that are absent *and* not
    predicted do not distort the result either.
    """

    class MeanIoU(_keras_metric_base()):
        def __init__(self):
            super().__init__(name=name)
            self.num_classes = int(num_classes)
            self.ignore_index = int(ignore_index)
            self.intersection = self.add_weight(
                shape=(self.num_classes,), initializer="zeros", name="intersection")
            self.union = self.add_weight(
                shape=(self.num_classes,), initializer="zeros", name="union")
            self.support = self.add_weight(
                shape=(self.num_classes,), initializer="zeros", name="support")

        def update_state(self, y_true, y_pred, sample_weight=None):
            tf = _tf()
            y_true = tf.cast(y_true, tf.int32)
            if y_true.shape.rank == 4:
                y_true = tf.squeeze(y_true, axis=-1)
            pred = tf.cast(tf.argmax(y_pred, axis=-1), tf.int32)
            valid = tf.cast(tf.not_equal(y_true, self.ignore_index), tf.float32)
            safe_true = tf.where(valid > 0, y_true, tf.zeros_like(y_true))

            target = tf.one_hot(safe_true, self.num_classes, dtype=tf.float32) \
                * tf.expand_dims(valid, -1)
            predicted = tf.one_hot(pred, self.num_classes, dtype=tf.float32) \
                * tf.expand_dims(valid, -1)

            inter = tf.reduce_sum(target * predicted, axis=(0, 1, 2))
            union = tf.reduce_sum(target + predicted - target * predicted, axis=(0, 1, 2))
            support = tf.reduce_sum(target, axis=(0, 1, 2))

            self.intersection.assign_add(inter)
            self.union.assign_add(union)
            self.support.assign_add(support)

        def result(self):
            tf = _tf()
            present = tf.cast(self.support > 0, tf.float32)
            iou = tf.math.divide_no_nan(self.intersection, self.union)
            return tf.math.divide_no_nan(tf.reduce_sum(iou * present),
                                         tf.reduce_sum(present))

        def reset_state(self):
            tf = _tf()
            self.intersection.assign(tf.zeros_like(self.intersection))
            self.union.assign(tf.zeros_like(self.union))
            self.support.assign(tf.zeros_like(self.support))

        def get_config(self):
            config = super().get_config()
            config.update({"num_classes": self.num_classes,
                           "ignore_index": self.ignore_index})
            return config

    return MeanIoU()


def make_per_class_iou(num_classes: int = NUM_CLASSES,
                       ignore_index: int = IGNORE_INDEX,
                       prefix: str = "iou"):
    """One Keras metric per class, named ``iou_soil``, ``iou_big_rock`` ..."""

    metrics = []
    for c in range(num_classes):
        metrics.append(_make_single_class_iou(c, num_classes, ignore_index,
                                               f"{prefix}_{CLASS_ID_TO_SHORT.get(c, c)}"))
    return metrics


def _make_single_class_iou(class_id: int, num_classes: int,
                           ignore_index: int, name: str):
    class SingleClassIoU(_keras_metric_base()):
        def __init__(self):
            super().__init__(name=name)
            self.class_id = int(class_id)
            self.num_classes = int(num_classes)
            self.ignore_index = int(ignore_index)
            self.intersection = self.add_weight(
                shape=(), initializer="zeros", name="intersection")
            self.union = self.add_weight(shape=(), initializer="zeros", name="union")
            self.support = self.add_weight(shape=(), initializer="zeros", name="support")

        def update_state(self, y_true, y_pred, sample_weight=None):
            tf = _tf()
            y_true = tf.cast(y_true, tf.int32)
            if y_true.shape.rank == 4:
                y_true = tf.squeeze(y_true, axis=-1)
            pred = tf.cast(tf.argmax(y_pred, axis=-1), tf.int32)
            valid = tf.cast(tf.not_equal(y_true, self.ignore_index), tf.float32)
            target_c = tf.cast(tf.equal(y_true, self.class_id), tf.float32) * valid
            pred_c = tf.cast(tf.equal(pred, self.class_id), tf.float32) * valid
            self.intersection.assign_add(tf.reduce_sum(target_c * pred_c))
            self.union.assign_add(tf.reduce_sum(target_c + pred_c - target_c * pred_c))
            self.support.assign_add(tf.reduce_sum(target_c))

        def result(self):
            tf = _tf()
            return tf.math.divide_no_nan(self.intersection, self.union)

        def reset_state(self):
            tf = _tf()
            self.intersection.assign(tf.zeros_like(self.intersection))
            self.union.assign(tf.zeros_like(self.union))
            self.support.assign(tf.zeros_like(self.support))

        def get_config(self):
            config = super().get_config()
            config.update({"class_id": self.class_id,
                           "num_classes": self.num_classes,
                           "ignore_index": self.ignore_index})
            return config

    return SingleClassIoU()


def default_metrics(num_classes: int = NUM_CLASSES,
                    ignore_index: int = IGNORE_INDEX) -> List[object]:
    """The metric set used by the training script and the evaluator."""
    metrics = [make_masked_accuracy(ignore_index)]
    metrics.extend(make_per_class_iou(num_classes, ignore_index))
    metrics.append(make_mean_iou(num_classes, ignore_index))
    return metrics


if __name__ == "__main__":  # pragma: no cover
    print("AI4Mars metrics")
    print("-" * 50)
    for m in default_metrics():
        print(" ", m.name)
