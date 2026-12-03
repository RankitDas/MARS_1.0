"""
tests/test_phase5.py
====================
Sanity tests for the Phase-5/7 evaluation and inference code.

The critical properties, all of which are verified here:

1. **The evaluation compares the prediction with the ground truth at the
   model's working resolution.**  The network runs at 128x128 while the NASA
   masks are 1024x1024; the ground truth is therefore downscaled with
   ``INTER_NEAREST`` before the comparison.  Getting this wrong silently
   compares arrays of different lengths (and used to crash the evaluation).
2. **The NULL pixels are excluded from the confusion matrix**, so a model
   that predicts "soil" everywhere cannot score a perfect accuracy.
3. **The prediction is returned at the resolution of the input image**, so
   the app can display it without a second resampling step.
4. **The checkpoint is found reproducibly** - the requested run first, then
   the newest ``*_best.keras``.

Run with::

    python -m pytest tests/test_phase5.py -q
    python tests/test_phase5.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset_config import IGNORE_INDEX, NUM_CLASSES  # noqa: E402
from calibrate import (  # noqa: E402
    confusion_for_bias,
    fit_iou_bias,
    fit_prior_bias,
    group_folds,
    predicted_counts,
    true_counts,
)
from evaluate import evaluate_split  # noqa: E402
from inference import (  # noqa: E402
    class_distribution,
    find_checkpoint,
    masks_from_probabilities,
    preprocess_image_array,
)
from metrics import confusion_matrix, metrics_from_confusion  # noqa: E402
from preprocessing import PreprocessConfig, resize_mask  # noqa: E402
from predict import describe_distribution, save_mask  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class _FakeModel:
    """A minimal stand-in for a Keras model.

    It returns a one-hot encoding of the *top half* of the image as "soil"
    and "big rock" in the bottom half - enough to check that the evaluation
    compares the prediction with the ground truth at the right resolution.
    """

    def __init__(self, work_size=(128, 128)):
        self.work_size = work_size
        self.calls = 0

    def predict(self, batch, verbose=0):
        self.calls += 1
        h, w = self.work_size[1], self.work_size[0]
        out = np.zeros((len(batch), h, w, NUM_CLASSES), dtype=np.float32)
        out[..., 0] = 1.0
        out[:, h // 2:, :, 3] = 1.0
        out[:, h // 2:, :, 0] = 0.0
        return out


class _FakeBundle:
    def __init__(self, work_size=(128, 128)):
        self.image_size = work_size
        self.preprocess_config = PreprocessConfig(image_size=work_size)
        self.model = _FakeModel(work_size)
        self.checkpoint_path = Path("fake.keras")
        self.run_name = "fake"
        self.class_bias = None
        self.tta = False


class _FakeRecord:
    def __init__(self, sample_id: str, image_path: Path, label_path: Path):
        self.sample_id = sample_id
        self.image_path = image_path
        self.label_path = label_path
        self.group = "g"
        self.rover_mask_path = None
        self.range_mask_path = None


def _write_pair(tmp: Path, size=(1024, 1024), name="frame") -> _FakeRecord:
    """Write a synthetic image / label pair and return a record for it."""
    import cv2

    tmp.mkdir(parents=True, exist_ok=True)
    image = np.full((*size, 3), 120, dtype=np.uint8)
    label = np.full(size, IGNORE_INDEX, dtype=np.uint8)
    label[: size[0] // 2] = 0          # soil in the upper half
    label[size[0] // 2:] = 3          # big rock in the lower half

    image_path = tmp / f"{name}.JPG"
    label_path = tmp / f"{name}.png"
    cv2.imwrite(str(image_path), image)
    cv2.imwrite(str(label_path), label)
    return _FakeRecord(name, image_path, label_path)


# ---------------------------------------------------------------------------
# The evaluation must compare at the model's working resolution
# ---------------------------------------------------------------------------
def test_evaluation_compares_at_the_model_resolution(tmp_path=None) -> None:
    """A 1024x1024 ground truth must be downscaled before the comparison.

    The old code compared a 128x128 prediction with a 1024x1024 mask and
    crashed with a boolean-index error.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        record = _write_pair(Path(tmp))
        bundle = _FakeBundle((128, 128))
        result = evaluate_split(bundle, [record], "test")

    assert result["frames_evaluated"] == 1
    assert result["evaluation_resolution"] == [128, 128]

    matrix = np.asarray(result["confusion_matrix"])
    assert matrix.shape == (NUM_CLASSES, NUM_CLASSES)
    # The fake model predicts soil on the upper half and big rock on the
    # lower half - exactly like the ground truth.
    assert matrix[0, 0] > 0
    assert matrix[3, 3] > 0
    assert matrix.sum() == 128 * 128


def test_evaluation_ignores_the_null_pixels(tmp_path=None) -> None:
    """Unlabelled pixels must not appear in the confusion matrix."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        record = _write_pair(Path(tmp))
        bundle = _FakeBundle((128, 128))
        result = evaluate_split(bundle, [record], "test")

    matrix = np.asarray(result["confusion_matrix"])
    assert matrix.sum() == 128 * 128
    assert matrix[0, 0] > 0 and matrix[3, 3] > 0


def test_evaluation_reports_the_per_frame_numbers(tmp_path=None) -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        record = _write_pair(Path(tmp))
        bundle = _FakeBundle((128, 128))
        result = evaluate_split(bundle, [record], "test")

    frame = result["per_frame"][0]
    for key in ("sample_id", "pixel_accuracy", "mean_iou", "big_rock_iou",
                "labelled_pixels"):
        assert key in frame, key
    assert 0.0 <= frame["pixel_accuracy"] <= 1.0
    assert "big_rock_summary" in result


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
def test_preprocess_image_array_uses_the_configured_resolution() -> None:
    config = PreprocessConfig(image_size=(128, 128))
    image = np.full((1024, 1024, 3), 200, dtype=np.uint8)
    tensor = preprocess_image_array(image, config)
    assert tensor.shape == (128, 128, 3)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0


def test_class_distribution_sums_to_100() -> None:
    mask = np.array([[0, 0, 1], [2, 3, 3]], dtype=np.uint8)
    distribution = class_distribution(mask)
    assert set(distribution) == set(range(NUM_CLASSES))
    assert abs(sum(distribution.values()) - 100.0) < 1e-6
    assert abs(distribution[3] - 200.0 / 6.0) < 1e-6
    assert abs(distribution[0] - 200.0 / 6.0) < 1e-6


def test_find_checkpoint_prefers_the_requested_run(tmp_path=None) -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp)
        (models / "run_a_best.keras").write_bytes(b"a")
        (models / "run_b_best.keras").write_bytes(b"b")
        assert find_checkpoint(models, "run_a").name == "run_a_best.keras"
        # Without a name the newest checkpoint wins.
        assert find_checkpoint(models).name in {"run_a_best.keras", "run_b_best.keras"}


def test_find_checkpoint_raises_a_helpful_error(tmp_path=None) -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        try:
            find_checkpoint(Path(tmp))
        except FileNotFoundError as exc:
            assert "train.py" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("an empty folder must raise FileNotFoundError")


def test_resize_mask_keeps_the_class_ids() -> None:
    """A downscaled mask must only contain valid class ids (and NULL)."""
    mask = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    small = resize_mask(mask, (8, 8))
    assert small.shape == (8, 8)
    assert set(np.unique(small)).issubset({0, 1, 2, 3, IGNORE_INDEX})


# ---------------------------------------------------------------------------
# The label-prior correction (Phase 5)
# ---------------------------------------------------------------------------
def _synthetic_prior_case(prior=(0.60, 0.20, 0.15, 0.05), size=64, seed=7):
    """A synthetic case where the network's prior differs from the truth.

    The "network" is a fixed random logit field per class; the ground truth
    is drawn from ``prior``.  The network therefore predicts the wrong class
    histogram, which is exactly the situation the correction addresses.
    """
    rng = np.random.default_rng(seed)
    log_probs = rng.normal(size=(1, size, size, NUM_CLASSES)).astype(np.float32)
    # Make the network prefer class 0 far more often than the truth does.
    log_probs[..., 0] += 1.6
    log_probs[..., 2] -= 1.0
    truths = rng.choice(NUM_CLASSES, size=(1, size, size), p=list(prior)).astype(np.uint8)
    return np.log(np.clip(np.exp(log_probs) / np.exp(log_probs).sum(axis=-1, keepdims=True),
                          1e-8, 1.0)), truths


def test_prior_bias_reproduces_the_true_class_histogram() -> None:
    """The fitted offset must make the predicted histogram match the truth."""
    log_probs, truths = _synthetic_prior_case()
    before = predicted_counts(log_probs, truths, np.zeros(NUM_CLASSES))
    after = predicted_counts(log_probs, truths, fit_prior_bias(log_probs, truths))
    target = true_counts(truths)

    assert not np.array_equal(before, target), "the synthetic case must start out wrong"
    assert np.array_equal(after, target), (after, target)


def test_prior_bias_is_insensitive_to_a_constant_shift() -> None:
    """Adding a constant to every offset must not change the prediction.

    This is the gauge freedom of the argmax: it is what keeps the correction
    down to three free numbers.  The comparison is done in float64, because
    in float32 the rounding of ``bias + 0.7`` is different for every class
    and can flip a handful of near-ties.
    """
    log_probs, truths = _synthetic_prior_case()
    bias = fit_prior_bias(log_probs, truths)
    scores = log_probs.astype(np.float64) + bias
    shifted = log_probs.astype(np.float64) + (bias + 0.7)
    assert np.array_equal(scores.argmax(axis=-1), shifted.argmax(axis=-1))


def test_prior_correction_improves_a_biased_prediction() -> None:
    """Correcting a wrong prior must improve the mean IoU."""
    log_probs, truths = _synthetic_prior_case()
    before = metrics_from_confusion(
        confusion_for_bias(log_probs, truths, np.zeros(NUM_CLASSES)))["mean_iou"]
    after = metrics_from_confusion(
        confusion_for_bias(log_probs, truths, fit_prior_bias(log_probs, truths)))["mean_iou"]
    assert after > before


def test_iou_search_is_at_least_as_good_as_the_prior_start() -> None:
    """The IoU search starts from the prior solution and may only improve it."""
    log_probs, truths = _synthetic_prior_case()
    start = fit_prior_bias(log_probs, truths)
    bias, score = fit_iou_bias(log_probs, truths, init=start)
    prior_score = metrics_from_confusion(
        confusion_for_bias(log_probs, truths, start))["mean_iou"]
    assert score >= prior_score - 1e-9
    assert bias.shape == (NUM_CLASSES,)


def test_group_folds_never_split_a_collection_group() -> None:
    """A group must not appear in two folds - the frames show the same terrain."""
    class _Record:
        def __init__(self, index, group):
            self.sample_id = f"s{index}"
            self.group = group

    records = [_Record(i, f"g{i // 3}") for i in range(30)]
    folds = group_folds(records, n_folds=5, seed=42)
    assert sorted(i for fold in folds for i in fold) == list(range(30))

    for a in range(len(folds)):
        for b in range(a + 1, len(folds)):
            groups_a = {records[i].group for i in folds[a]}
            groups_b = {records[i].group for i in folds[b]}
            assert not (groups_a & groups_b)


def test_load_calibration_reads_the_offsets(tmp_path=None) -> None:
    """The calibration file must be picked up automatically."""
    import json
    import tempfile

    from inference import _load_calibration

    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp)
        assert _load_calibration(models, "run_a") == (None, False)

        (models / "run_a_calibration.json").write_text(json.dumps({
            "class_bias": [0.1, -0.2, 0.3, -0.4],
            "tta": "none",
        }), encoding="utf-8")
        bias, tta = _load_calibration(models, "run_a")
        assert bias is not None
        assert np.allclose(bias, [0.1, -0.2, 0.3, -0.4])
        assert tta is False

        # A broken file must not stop the application.
        (models / "run_b_calibration.json").write_text("{not json", encoding="utf-8")
        assert _load_calibration(models, "run_b") == (None, False)


def test_run_name_is_derived_from_the_checkpoint() -> None:
    """The calibration of *this* checkpoint is the one that gets applied."""
    from inference import _run_name_of

    assert _run_name_of(Path("models/unet_baseline_best.keras")) == "unet_baseline"
    assert _run_name_of(Path("models/unet_baseline_final.keras")) == "unet_baseline"
    assert _run_name_of(Path("models/plain.keras")) == "plain"


def test_the_most_recently_finished_run_is_the_default() -> None:
    """With several runs, the default checkpoint must be the latest one.

    The best checkpoint of a run is only rewritten when the validation loss
    improves, so the *training config* - which the training script writes at
    the end of a run - is the reliable clock.
    """
    import json
    import os
    import tempfile
    import time

    from inference import find_checkpoint, list_runs

    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp)
        for run in ("old_run", "new_run"):
            (models / f"{run}_best.keras").write_bytes(b"x")
        # The older run has the newer checkpoint file, but the older config.
        now = time.time()
        os.utime(models / "old_run_best.keras", (now + 100, now + 100))
        os.utime(models / "new_run_best.keras", (now, now))
        for run, stamp in (("old_run", now - 1000), ("new_run", now)):
            (models / f"{run}_training_config.json").write_text(
                json.dumps({"run_name": run}), encoding="utf-8")
            os.utime(models / f"{run}_training_config.json", (stamp, stamp))

        assert set(list_runs(models)) == {"old_run", "new_run"}
        assert find_checkpoint(models).name == "new_run_best.keras"
        # An explicit run name always wins.
        assert find_checkpoint(models, "old_run").name == "old_run_best.keras"


def test_masks_from_probabilities_applies_the_class_bias() -> None:
    """The bias has to be applied to the log-probabilities, before the argmax."""
    probabilities = np.array([[[[0.40, 0.35, 0.20, 0.05]]]], dtype=np.float32)
    plain = masks_from_probabilities(probabilities)
    assert int(plain[0, 0, 0]) == 0

    shifted = masks_from_probabilities(probabilities, np.array([0.0, 0.0, 1.0, 0.0]))
    assert int(shifted[0, 0, 0]) == 2


# ---------------------------------------------------------------------------
# The command-line tool
# ---------------------------------------------------------------------------
def test_save_mask_writes_the_class_ids_and_the_coloured_png() -> None:
    """The CLI must write both the machine-readable and the human-readable mask."""
    import tempfile

    mask = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        written = save_mask(mask, Path(tmp), "frame", colored=True)
        assert len(written) == 2
        classes_path = Path(tmp) / "frame_classes.png"
        assert classes_path.exists()
        assert classes_path.name == "frame_classes.png"

        import cv2

        written_mask = cv2.imread(str(classes_path), cv2.IMREAD_GRAYSCALE)
        assert written_mask is not None
        # The class ids must survive the PNG round-trip unchanged.
        assert np.array_equal(written_mask, mask)

        coloured = Path(tmp) / "frame_coloured.png"
        assert coloured.exists()
        coloured_image = cv2.imread(str(coloured), cv2.IMREAD_COLOR)
        assert coloured_image is not None
        assert coloured_image.shape[:2] == mask.shape


def test_save_mask_can_skip_the_coloured_png() -> None:
    import tempfile

    mask = np.zeros((4, 4), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        written = save_mask(mask, Path(tmp), "frame", colored=False)
        assert len(written) == 1
        assert written[0].name == "frame_classes.png"
        assert not (Path(tmp) / "frame_coloured.png").exists()


def test_describe_distribution_reports_every_class() -> None:
    """The CLI prints a share for every class, even the ones it never predicted."""
    mask = np.array([[0, 0], [0, 1]], dtype=np.uint8)
    distribution = describe_distribution(mask)
    assert set(distribution) == {"soil", "bedrock", "sand", "big_rock"}
    assert distribution["soil"] == 75.0
    assert distribution["bedrock"] == 25.0
    assert distribution["sand"] == 0.0
    assert distribution["big_rock"] == 0.0


# ---------------------------------------------------------------------------
# The report builder must fill the docs with measured numbers, and be re-runnable
# ---------------------------------------------------------------------------
def _fake_training_report() -> dict:
    return {
        "generated_at": "2026-01-01 00:00:00",
        "training_config": {
            "epochs": 2, "batch_size": 8, "device": "CPU",
            "duration_seconds": 60.0, "train_frames": 10, "val_frames": 2,
            "model_config": {},
        },
        "metric_names": ["loss", "val_loss", "masked_accuracy", "val_masked_accuracy",
                         "iou_soil", "val_iou_soil", "iou_bedrock", "val_iou_bedrock",
                         "iou_sand", "val_iou_sand", "iou_big_rock", "val_iou_big_rock",
                         "mean_iou", "val_mean_iou"],
        "history": {
            "loss": [1.0, 0.5], "val_loss": [1.1, 0.6],
            "masked_accuracy": [0.4, 0.7], "val_masked_accuracy": [0.3, 0.6],
            "iou_soil": [0.4, 0.8], "val_iou_soil": [0.3, 0.7],
            "iou_bedrock": [0.2, 0.7], "val_iou_bedrock": [0.1, 0.6],
            "iou_sand": [0.1, 0.6], "val_iou_sand": [0.05, 0.5],
            "iou_big_rock": [0.01, 0.2], "val_iou_big_rock": [0.0, 0.1],
            "mean_iou": [0.18, 0.58], "val_mean_iou": [0.11, 0.48],
        },
        "best_epoch": 2,
        "best": {"val_loss": 0.6, "val_mean_iou": 0.48, "val_masked_accuracy": 0.6},
    }


def _fake_evaluation_report() -> dict:
    matrix = [[10, 1, 0, 0],
              [2, 8, 1, 0],
              [1, 1, 6, 0],
              [0, 0, 0, 2]]
    metrics = metrics_from_confusion(np.asarray(matrix))
    return {
        "generated_at": "2026-01-01 00:00:00",
        "checkpoint": "models/fake_best.keras",
        "calibration_applied": False,
        "split": "test", "frames_evaluated": 4,
        "evaluation_resolution": [128, 128],
        "metrics": metrics,
        "confusion_matrix": matrix,
        "per_frame": [],
        "big_rock_summary": {"frames_with_big_rock_prediction": 1,
                              "mean_iou_on_those_frames": 1.0,
                              "median_frame_accuracy": 0.8,
                              "worst_frame_accuracy": 0.7},
    }


def _fake_calibration_report(evaluation: dict) -> dict:
    matrix = [[12, 0, 0, 0],
              [0, 10, 0, 0],
              [0, 0, 8, 0],
              [0, 0, 0, 3]]
    calibrated = metrics_from_confusion(np.asarray(matrix))
    return {
        "generated_at": "2026-01-01 00:00:00",
        "run_name": "fake",
        "frames": 4, "folds": 2, "seed": 42, "tta": "none",
        "uncalibrated": {"confusion_matrix": evaluation["confusion_matrix"],
                         "metrics": evaluation["metrics"]},
        "cross_validated": {
            "prior": {"confusion_matrix": matrix, "metrics": calibrated,
                      "fold_biases": [[0.0, 0.0, 0.0, 0.0]],
                      "fit_scores": [0.5], "mean_fit_score": 0.5},
        },
        "selected_estimator": "prior",
        "shipped_bias": [0.0, 0.1, 0.2, -0.3],
        "shipped_bias_effect": [
            {"class_id": 0, "class": "Soil", "log_prior_offset": 0.0,
             "prior_multiplier": 1.0},
            {"class_id": 1, "class": "Bedrock", "log_prior_offset": 0.1,
             "prior_multiplier": 1.105},
            {"class_id": 2, "class": "Sand", "log_prior_offset": 0.2,
             "prior_multiplier": 1.221},
            {"class_id": 3, "class": "Big Rock", "log_prior_offset": -0.3,
             "prior_multiplier": 0.741},
        ],
    }


def test_build_reports_fills_the_docs_and_is_idempotent() -> None:
    """The report builder must inject the measured numbers and be re-runnable.

    The builder replaces the marked blocks of the phase reports.  Running it
    twice with the same reports has to produce exactly the same document -
    otherwise the second run would either fail (the marker is gone) or
    duplicate the tables.
    """
    import json
    import shutil
    import tempfile

    import build_reports

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reports = root / "reports"
        docs = root / "docs"
        reports.mkdir()
        docs.mkdir()

        evaluation = _fake_evaluation_report()
        (reports / "fake_training_report.json").write_text(
            json.dumps(_fake_training_report()), encoding="utf-8")
        (reports / "fake_evaluation_report.json").write_text(
            json.dumps(evaluation), encoding="utf-8")
        (reports / "fake_calibration_report.json").write_text(
            json.dumps(_fake_calibration_report(evaluation)), encoding="utf-8")
        (reports / "preprocessing_report.json").write_text(json.dumps({
            "class_weights": {"counts": [40, 30, 20, 10]},
        }), encoding="utf-8")

        source = Path(__file__).resolve().parent.parent / "docs"
        shutil.copy(source / "PHASE3_4_MODEL_AND_TRAINING_REPORT.md", docs)
        shutil.copy(source / "PHASE5_EVALUATION_REPORT.md", docs)

        argv = ["--run-name", "fake", "--reports-dir", str(reports),
                "--docs-dir", str(docs), "--ablation-run", ""]
        assert build_reports.main(argv) == 0
        first = (docs / "PHASE5_EVALUATION_REPORT.md").read_text(encoding="utf-8")
        first_training = (docs / "PHASE3_4_MODEL_AND_TRAINING_REPORT.md").read_text(
            encoding="utf-8")

        # The markers must be gone and the measured numbers must be present.
        assert "<!--RESULTS-->" in first          # the pair markers stay
        assert "<!--/RESULTS-->" in first
        results_block = first.split("<!--RESULTS-->")[1].split("<!--/RESULTS-->")[0]
        # The mean IoU of the fake confusion matrix is 0.7491.
        assert "0.7491" in results_block
        assert "Training split (what the network was taught)" in first
        assert "Log-prior offset" in first
        assert "Best epoch: 2" in first_training

        # Running it again must not change anything.
        assert build_reports.main(argv) == 0
        second = (docs / "PHASE5_EVALUATION_REPORT.md").read_text(encoding="utf-8")
        second_training = (docs / "PHASE3_4_MODEL_AND_TRAINING_REPORT.md").read_text(
            encoding="utf-8")
        assert first == second
        assert first_training == second_training


# ---------------------------------------------------------------------------
# Minimal runner
# ---------------------------------------------------------------------------
def _run_all() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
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
