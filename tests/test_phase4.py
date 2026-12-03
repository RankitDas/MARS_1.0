"""
tests/test_phase4.py
====================
Sanity tests for the Phase-4 loss functions and metrics.

The critical properties, all of which are verified here:

1. **NULL pixels (255) must not contribute to the loss.**  A loss that counts
   the unlabelled pixels teaches the network to predict "nothing", which is
   44.6 % of every mask.
2. **The Dice loss must reward a perfect prediction** (loss -> 0) and punish a
   wrong one (loss -> 1).
3. **The class weights must favour the rare class.**
4. **The metrics must ignore the NULL pixels** - a model that predicts "soil"
   everywhere must not score 100 % accuracy.

Run with::

    python -m pytest tests/test_phase4.py -q
    python tests/test_phase4.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset_config import IGNORE_INDEX, NUM_CLASSES  # noqa: E402
from losses import (  # noqa: E402
    CombinedLoss,
    DiceLoss,
    MaskedCategoricalCrossentropy,
    dice_coefficient,
    weights_from_counts,
)
from metrics import (  # noqa: E402
    confusion_matrix,
    evaluate_masks,
    format_metrics_table,
    make_masked_accuracy,
    make_mean_iou,
    metrics_from_confusion,
)


def _tf():
    import tensorflow as tf

    return tf


def _one_hot(mask: np.ndarray) -> np.ndarray:
    """Perfect one-hot prediction of a class-id mask (NULL -> all zeros)."""
    out = np.zeros((*mask.shape, NUM_CLASSES), dtype=np.float32)
    for c in range(NUM_CLASSES):
        out[..., c] = (mask == c).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Cross-entropy
# ---------------------------------------------------------------------------
def test_cross_entropy_ignores_null_pixels() -> None:
    """Changing a NULL pixel must not change the loss at all."""
    tf = _tf()
    loss = MaskedCategoricalCrossentropy()
    mask = np.array([[0, 1, IGNORE_INDEX]], dtype=np.uint8)
    probs = np.zeros((1, 1, 3, NUM_CLASSES), dtype=np.float32)
    probs[0, 0, 0] = [0.8, 0.05, 0.05, 0.10]
    probs[0, 0, 1] = [0.1, 0.8, 0.05, 0.05]
    before = float(loss(tf.constant(mask), tf.constant(probs)).numpy())
    probs_changed = probs.copy()
    probs_changed[0, 0, 2] = [0.01, 0.01, 0.97, 0.01]
    after = float(loss(tf.constant(mask), tf.constant(probs_changed)).numpy())
    assert abs(before - after) < 1e-6


def test_cross_entropy_is_zero_for_a_perfect_prediction() -> None:
    tf = _tf()
    loss = MaskedCategoricalCrossentropy()
    mask = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    value = float(loss(tf.constant(mask), tf.constant(_one_hot(mask))).numpy())
    assert value < 1e-6


def test_cross_entropy_applies_class_weights() -> None:
    """A wrong prediction on a heavily weighted class must cost more."""
    tf = _tf()
    mask = np.array([[0, 3]], dtype=np.uint8)
    probs = np.zeros((1, 1, 2, NUM_CLASSES), dtype=np.float32)
    probs[0, 0, 0] = [0.7, 0.1, 0.1, 0.1]      # wrong (truth = soil)
    probs[0, 0, 1] = [0.1, 0.1, 0.1, 0.7]      # wrong (truth = big rock)

    light = MaskedCategoricalCrossentropy(class_weights={0: 1.0, 3: 1.0})
    heavy = MaskedCategoricalCrossentropy(class_weights={0: 0.1, 3: 5.0})
    light_value = float(light(tf.constant(mask), tf.constant(probs)).numpy())
    heavy_value = float(heavy(tf.constant(mask), tf.constant(probs)).numpy())
    assert heavy_value > light_value


# ---------------------------------------------------------------------------
# Dice
# ---------------------------------------------------------------------------
def test_dice_is_one_for_a_perfect_prediction() -> None:
    tf = _tf()
    mask = np.array([[0, 1, 2, 3, IGNORE_INDEX]], dtype=np.uint8)
    dice = dice_coefficient(tf.constant(mask),
                            tf.constant(_one_hot(mask)))
    assert float(tf.reduce_min(dice).numpy()) > 0.99


def test_dice_is_zero_for_a_wrong_prediction() -> None:
    tf = _tf()
    mask = np.array([[0, 0, 0, 0]], dtype=np.uint8)
    wrong = np.zeros((1, 1, 4, NUM_CLASSES), dtype=np.float32)
    wrong[0, 0, :, 1] = 1.0                       # everything predicted as bedrock
    dice = dice_coefficient(tf.constant(mask), tf.constant(wrong))
    assert float(tf.reduce_max(dice).numpy()) < 0.01


def test_dice_loss_is_zero_for_a_perfect_prediction() -> None:
    tf = _tf()
    loss = DiceLoss()
    mask = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    value = float(loss(tf.constant(mask), tf.constant(_one_hot(mask))).numpy())
    assert value < 1e-3


def test_dice_loss_ignores_null_pixels() -> None:
    tf = _tf()
    loss = DiceLoss()
    mask = np.array([[0, IGNORE_INDEX]], dtype=np.uint8)
    good = _one_hot(np.array([[0, 0]], dtype=np.uint8))
    value = float(loss(tf.constant(mask), tf.constant(good)).numpy())
    assert value < 1e-3


# ---------------------------------------------------------------------------
# Combined loss
# ---------------------------------------------------------------------------
def test_combined_loss_is_a_weighted_sum() -> None:
    tf = _tf()
    mask = np.array([[0, 1, 2, 3, IGNORE_INDEX]], dtype=np.uint8)
    probs = np.random.default_rng(0).random((1, 1, 5, NUM_CLASSES)).astype(np.float32)
    probs /= probs.sum(axis=-1, keepdims=True)

    ce = MaskedCategoricalCrossentropy()
    dice = DiceLoss()
    combined = CombinedLoss(ce_weight=0.5, dice_weight=0.5)

    expected = 0.5 * float(ce(tf.constant(mask), tf.constant(probs)).numpy()) \
        + 0.5 * float(dice(tf.constant(mask), tf.constant(probs)).numpy())
    actual = float(combined(tf.constant(mask), tf.constant(probs)).numpy())
    assert abs(expected - actual) < 1e-4


def test_combined_loss_never_goes_below_zero_for_a_perfect_prediction() -> None:
    tf = _tf()
    mask = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    combined = CombinedLoss()
    value = float(combined(tf.constant(mask), tf.constant(_one_hot(mask))).numpy())
    assert value >= 0.0


# ---------------------------------------------------------------------------
# Class weights
# ---------------------------------------------------------------------------
def test_weights_favour_the_rare_class() -> None:
    # Counts taken from the measured training split: soil >> sand > bedrock > big rock.
    counts = [93_000_000, 1_300_000, 5_000_000, 400_000]
    weights = weights_from_counts(counts, power=1.0)
    assert weights[3] > weights[1] > weights[2] > weights[0]
    assert abs(sum(weights.values()) / NUM_CLASSES - 1.0) < 1e-6


def test_soft_weights_are_less_extreme() -> None:
    counts = [93_000_000, 1_300_000, 5_000_000, 400_000]
    hard = weights_from_counts(counts, power=1.0)
    soft = weights_from_counts(counts, power=0.5)
    assert soft[3] < hard[3]
    assert soft[0] > hard[0]


# ---------------------------------------------------------------------------
# Metrics (NumPy implementation)
# ---------------------------------------------------------------------------
def test_confusion_matrix_ignores_null_pixels() -> None:
    truth = np.array([0, 1, 2, 3, IGNORE_INDEX, IGNORE_INDEX])
    pred = np.array([0, 1, 2, 3, 0, 1])
    matrix = confusion_matrix(truth, pred)
    assert matrix.sum() == 4
    assert matrix[0, 0] == 1 and matrix[3, 3] == 1


def test_perfect_prediction_scores_one() -> None:
    truth = np.array([0, 1, 2, 3, 0, 1])
    result = evaluate_masks(truth, truth)
    assert abs(result["pixel_accuracy"] - 1.0) < 1e-9
    assert abs(result["mean_iou"] - 1.0) < 1e-9
    for row in result["per_class"].values():
        assert abs(row["iou"] - 1.0) < 1e-9


def test_all_soil_prediction_has_zero_recall_for_the_rare_class() -> None:
    truth = np.array([0, 0, 0, 3, 3])
    pred = np.zeros(5, dtype=np.int64)
    result = evaluate_masks(truth, pred)
    assert result["per_class"]["3"]["recall"] == 0.0
    assert result["per_class"]["0"]["recall"] == 1.0


def test_metrics_table_contains_every_class() -> None:
    truth = np.array([0, 1, 2, 3])
    text = format_metrics_table(evaluate_masks(truth, truth))
    for name in ("soil", "bedrock", "sand", "big_rock"):
        assert name in text


# ---------------------------------------------------------------------------
# Metrics (Keras implementation)
# ---------------------------------------------------------------------------
def test_masked_accuracy_ignores_null_pixels() -> None:
    tf = _tf()
    metric = make_masked_accuracy()
    truth = np.array([[[0, 1, IGNORE_INDEX]]], dtype=np.uint8)
    probs = np.zeros((1, 1, 3, NUM_CLASSES), dtype=np.float32)
    probs[0, 0, 0] = [1, 0, 0, 0]
    probs[0, 0, 1] = [1, 0, 0, 0]   # wrong, but the truth is bedrock
    probs[0, 0, 2] = [1, 0, 0, 0]   # ignored pixel
    metric.update_state(tf.constant(truth), tf.constant(probs))
    assert abs(float(metric.result().numpy()) - 0.5) < 1e-6


def test_mean_iou_is_one_for_a_perfect_prediction() -> None:
    tf = _tf()
    metric = make_mean_iou()
    truth = np.array([[[0, 1, 2, 3]]], dtype=np.uint8)
    metric.update_state(tf.constant(truth), tf.constant(_one_hot(truth)))
    assert abs(float(metric.result().numpy()) - 1.0) < 1e-6


def test_metrics_can_be_reset() -> None:
    tf = _tf()
    metric = make_mean_iou()
    truth = np.array([[[0, 1, 2, 3]]], dtype=np.uint8)
    metric.update_state(tf.constant(truth), tf.constant(_one_hot(truth)))
    metric.reset_state()
    assert float(metric.result().numpy()) == 0.0


# ---------------------------------------------------------------------------
# Minimal runner
# ---------------------------------------------------------------------------
def _run_all() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {test.__name__}: {exc}")
        except Exception as exc:  # pragma: no cover
            failed += 1
            print(f"  ERROR {test.__name__}: {type(exc).__name__}: {exc}")
    print()
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
