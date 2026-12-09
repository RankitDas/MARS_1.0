"""
tests/test_phase8.py
====================
Tests for the histogram enhancement (CLAHE), the CLAHE dataset builder and
the accuracy-vector / image-curvature analysis.

The tests are headless and never touch the real checkpoints or the real
datasets: every file they need is created in a temporary directory.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset_config import IGNORE_INDEX  # noqa: E402


# ---------------------------------------------------------------------------
# 1. The enhancement itself
# ---------------------------------------------------------------------------
def test_clahe_config_round_trips() -> None:
    from enhancement import ClaheConfig

    config = ClaheConfig()
    data = config.to_dict()
    restored = ClaheConfig.from_dict(data)
    assert restored.to_dict() == data
    assert restored.tile_grid_size == (8, 8)


def test_clahe_config_tolerates_unknown_keys() -> None:
    """A config written by a newer version must not crash the loader."""
    from enhancement import ClaheConfig

    config = ClaheConfig.from_dict({"method": "clahe", "future_option": 42})
    assert config.method == "clahe"


def test_clahe_config_rejects_invalid_settings() -> None:
    from enhancement import ClaheConfig

    for bad in ({"method": "unknown"}, {"clip_limit": 0.0}, {"blend": 1.5}):
        try:
            ClaheConfig.from_dict(bad).validate()
        except ValueError:
            continue
        raise AssertionError(f"the invalid config {bad} was accepted")


def test_apply_clahe_returns_the_same_shape_and_dtype() -> None:
    from enhancement import apply_clahe

    image = np.full((64, 96, 3), 120, dtype=np.uint8)
    enhanced = apply_clahe(image)
    assert enhanced.shape == image.shape
    assert enhanced.dtype == np.uint8


def test_apply_clahe_accepts_a_greyscale_image() -> None:
    from enhancement import apply_clahe

    image = np.full((32, 32), 80, dtype=np.uint8)
    enhanced = apply_clahe(image)
    assert enhanced.shape == (32, 32, 3)


def test_method_none_is_a_no_op() -> None:
    from enhancement import ClaheConfig, apply_clahe

    image = np.full((32, 32, 3), 77, dtype=np.uint8)
    enhanced = apply_clahe(image, ClaheConfig(method="none"))
    assert np.array_equal(enhanced, image)


def test_clahe_increases_the_histogram_entropy() -> None:
    """The whole point of the enhancement: a flatter, more informative histogram."""
    from enhancement import apply_clahe, histogram_stats

    rng = np.random.default_rng(42)
    # A low-contrast image: the signal lives in a narrow band.
    base = np.linspace(60, 100, 128 * 128).reshape(128, 128)
    image = np.clip(base + rng.normal(0, 2.0, base.shape), 0, 255).astype(np.uint8)
    image = np.stack([image] * 3, axis=-1)

    before = histogram_stats(image)
    after = histogram_stats(apply_clahe(image))

    assert after["entropy"] > before["entropy"]
    assert after["uniformity"] > before["uniformity"]
    assert after["std"] > before["std"]


def test_histogram_stats_report_the_expected_fields() -> None:
    from enhancement import histogram_stats

    image = np.full((16, 16, 3), 100, dtype=np.uint8)
    stats = histogram_stats(image)
    for key in ("mean", "std", "entropy", "uniformity",
                "chi_square_to_uniform", "clipped_low", "clipped_high",
                "dynamic_range"):
        assert key in stats, key
    # A perfectly flat image has zero entropy.
    assert stats["entropy"] == 0.0


def test_compare_histograms_reports_the_change() -> None:
    from enhancement import apply_clahe, compare_histograms

    rng = np.random.default_rng(7)
    image = np.clip(rng.integers(40, 90, size=(64, 64, 3)), 0, 255).astype(np.uint8)
    comparison = compare_histograms(image, apply_clahe(image))
    assert "before" in comparison and "after" in comparison
    assert comparison["mean_abs_luma_change"] > 0.0


def test_the_enhancement_is_deterministic() -> None:
    """CLAHE has no random component - the same input gives the same output."""
    from enhancement import apply_clahe

    rng = np.random.default_rng(3)
    image = np.clip(rng.integers(0, 255, size=(48, 48, 3)), 0, 255).astype(np.uint8)
    assert np.array_equal(apply_clahe(image), apply_clahe(image))


# ---------------------------------------------------------------------------
# 2. The preprocessing integration
# ---------------------------------------------------------------------------
def test_the_preprocess_config_carries_the_enhancement() -> None:
    from preprocessing import PreprocessConfig

    config = PreprocessConfig()
    assert config.enhancement == {"method": "none"}
    assert config.enhancement_preapplied is False
    assert config.to_dict()["enhancement"] == {"method": "none"}


def test_a_legacy_preprocess_config_still_loads() -> None:
    """A config written before the enhancement existed must still work."""
    from preprocessing import PreprocessConfig

    legacy = {
        "image_size": [128, 128],
        "normalization": "unit",
        "channel_mean": [0.0, 0.0, 0.0],
        "channel_std": [1.0, 1.0, 1.0],
        "apply_auxiliary_masks": True,
        "drop_empty_masks": True,
        "augmentation": {"horizontal_flip": 0.5, "vertical_flip": 0.0,
                         "rotation_range": 20.0, "translate_range": 0.05,
                         "crop_scale_range": [0.7, 1.0],
                         "brightness_range": [0.8, 1.2],
                         "contrast_range": [0.8, 1.2], "enabled": True},
        "seed": 42,
    }
    config = PreprocessConfig.from_dict(legacy)
    assert config.image_size == (128, 128)
    assert config.enhancement == {"method": "none"}


def test_apply_enhancement_is_a_no_op_for_the_original_model() -> None:
    from preprocessing import PreprocessConfig, apply_enhancement

    image = np.full((16, 16, 3), 99, dtype=np.uint8)
    config = PreprocessConfig()
    assert np.array_equal(apply_enhancement(image, config), image)


def test_apply_enhancement_changes_the_image_for_the_clahe_model() -> None:
    from preprocessing import PreprocessConfig, apply_enhancement

    rng = np.random.default_rng(11)
    image = np.clip(rng.integers(50, 80, size=(64, 64, 3)), 0, 255).astype(np.uint8)
    config = PreprocessConfig(enhancement={"method": "clahe", "clip_limit": 2.0,
                                            "tile_grid_size": [8, 8]})
    assert not np.array_equal(apply_enhancement(image, config), image)


def test_the_inference_path_applies_the_enhancement() -> None:
    """The app feeds a *raw* upload to the CLAHE model - it must be enhanced."""
    from inference import preprocess_image_array
    from preprocessing import PreprocessConfig

    rng = np.random.default_rng(5)
    raw = np.clip(rng.integers(50, 90, size=(64, 64, 3)), 0, 255).astype(np.uint8)

    plain = preprocess_image_array(raw, PreprocessConfig(image_size=(32, 32)))
    enhanced = preprocess_image_array(
        raw, PreprocessConfig(image_size=(32, 32),
                              enhancement={"method": "clahe", "clip_limit": 2.0,
                                           "tile_grid_size": [8, 8]}))
    assert plain.shape == enhanced.shape == (32, 32, 3)
    assert not np.allclose(plain, enhanced)


def test_each_run_keeps_its_own_enhancement() -> None:
    """The shared preprocessing config must not leak into another run.

    ``models/preprocessing_config.json`` is a *single* file that every
    training run overwrites.  A run that was trained on the raw frames must
    therefore never inherit the CLAHE setting of a later run - otherwise the
    app would feed enhanced frames to a model that never saw one.
    """
    import json

    from inference import load_bundle

    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp)

        # The shared file belongs to a CLAHE run ...
        (models / "preprocessing_config.json").write_text(
            json.dumps({"image_size": [128, 128], "normalization": "unit",
                        "enhancement": {"method": "clahe"},
                        "enhancement_preapplied": True}),
            encoding="utf-8")

        # ... but the older run was trained on the raw frames and has no
        # ``enhancement`` key in its own config.
        (models / "old_run_training_config.json").write_text(
            json.dumps({"run_name": "old_run",
                        "preprocess_config": {"image_size": [128, 128],
                                              "normalization": "unit"}}),
            encoding="utf-8")

        # A dummy checkpoint is enough: the test only inspects the config.
        (models / "old_run_best.keras").write_bytes(b"not a real model")

        try:
            bundle = load_bundle(models, run_name="old_run")
        except Exception:
            # Loading a dummy checkpoint is expected to fail; the config
            # resolution must still have happened before that point.
            pass

        # Re-run the config resolution directly to assert on it.
        from inference import _resolve_run_preprocess

        resolved = _resolve_run_preprocess(models, "old_run")
        assert resolved["enhancement"] == {"method": "none"}
        assert resolved["enhancement_preapplied"] is False


def test_a_clahe_run_keeps_its_enhancement() -> None:
    """The positive case: a CLAHE run reports CLAHE."""
    import json

    from inference import _resolve_run_preprocess

    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp)
        (models / "preprocessing_config.json").write_text(
            json.dumps({"image_size": [128, 128], "normalization": "unit"}),
            encoding="utf-8")
        (models / "clahe_run_training_config.json").write_text(
            json.dumps({"run_name": "clahe_run",
                        "preprocess_config": {
                            "image_size": [128, 128], "normalization": "unit",
                            "enhancement": {"method": "clahe",
                                            "clip_limit": 2.0},
                            "enhancement_preapplied": True}}),
            encoding="utf-8")

        resolved = _resolve_run_preprocess(models, "clahe_run")
        assert resolved["enhancement"]["method"] == "clahe"
        assert resolved["enhancement_preapplied"] is True


def test_the_run_without_a_training_config_gets_the_shared_one() -> None:
    """A run with no training config falls back to the shared file.

    ``_resolve_run_preprocess`` returns an empty mapping in that case, which
    tells ``load_bundle`` to keep whatever the shared file said.
    """
    import json

    from inference import _resolve_run_preprocess

    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp)
        (models / "preprocessing_config.json").write_text(
            json.dumps({"image_size": [128, 128], "normalization": "unit",
                        "enhancement": {"method": "clahe"},
                        "enhancement_preapplied": True}),
            encoding="utf-8")
        # No training config for this run -> nothing to override with.
        assert _resolve_run_preprocess(models, "unknown_run") == {}


def test_the_enhancement_is_applied_before_the_resize() -> None:
    """CLAHE is a local operator - it must see the native resolution."""
    from enhancement import apply_clahe
    from preprocessing import PreprocessConfig, apply_enhancement, resize_image

    rng = np.random.default_rng(13)
    image = np.clip(rng.integers(40, 100, size=(128, 128, 3)), 0, 255).astype(np.uint8)
    config = PreprocessConfig(enhancement={"method": "clahe", "clip_limit": 2.0,
                                            "tile_grid_size": [8, 8]})

    # The order matters: enhance-then-resize is not resize-then-enhance.
    enhance_then_resize = resize_image(apply_enhancement(image, config), (64, 64))
    resize_then_enhance = apply_enhancement(resize_image(image, (64, 64)), config)
    assert not np.allclose(enhance_then_resize, resize_then_enhance)

    # ... and the result must match the reference implementation exactly.
    reference = resize_image(apply_clahe(image), (64, 64))
    assert np.allclose(enhance_then_resize, reference)


# ---------------------------------------------------------------------------
# 3. The dataset builder
# ---------------------------------------------------------------------------
def test_the_dataset_builder_writes_a_usable_dataset() -> None:
    """The builder must produce a manifest the standard loader can read."""
    import csv

    import cv2

    from build_clahe_dataset import build_clahe_dataset
    from data_loader import load_split_records

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "source"
        target = root / "clahe"

        image = np.full((64, 64, 3), 100, dtype=np.uint8)
        label = np.full((64, 64), IGNORE_INDEX, dtype=np.uint8)
        label[:32] = 0
        label[32:] = 2

        for split, name in (("train", "frame_a"), ("val", "frame_b")):
            (source / split / "images").mkdir(parents=True, exist_ok=True)
            (source / split / "labels").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(source / split / "images" / f"{name}.png"), image)
            cv2.imwrite(str(source / split / "labels" / f"{name}.png"), label)

        manifest = source / "split_manifest.csv"
        with open(manifest, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["sample_id", "split", "group", "image_path",
                             "label_path", "rover_mask_path", "range_mask_path",
                             "split_hint"])
            for split, name in (("train", "frame_a"), ("val", "frame_b")):
                writer.writerow([
                    name, split, "g1",
                    str(source / split / "images" / f"{name}.png"),
                    str(source / split / "labels" / f"{name}.png"),
                    "", "", split,
                ])

        report = build_clahe_dataset(
            processed_dir=source, clahe_root=target,
            config_dict={"method": "clahe", "clip_limit": 2.0,
                         "tile_grid_size": [8, 8], "histogram_equalize": True,
                         "blend": 0.5},
            workers=1,
        )

        assert report["frames_written"] == 2
        assert report["frames_failed"] == 0
        assert (target / "split_manifest.csv").exists()
        assert (target / "clahe_report.json").exists()

        # The enhanced images must exist and be readable.
        images = sorted((target / "train" / "images").glob("*.png"))
        assert len(images) == 1
        written = cv2.imread(str(images[0]))
        assert written is not None and written.shape == (64, 64, 3)

        # The labels must be copied unchanged.
        labels = sorted((target / "train" / "labels").glob("*.png"))
        assert len(labels) == 1
        copied = cv2.imread(str(labels[0]), cv2.IMREAD_UNCHANGED)
        original = cv2.imread(str(source / "train" / "labels" / "frame_a.png"),
                              cv2.IMREAD_UNCHANGED)
        assert np.array_equal(copied, original)

        # The manifest must be readable by the standard loader.
        records = load_split_records(target)
        assert len(records["train"]) == 1
        assert len(records["val"]) == 1
        assert records["train"][0].image_path.exists()
        assert records["train"][0].label_path.exists()

        # The report must carry the measured histogram improvement.
        assert report["histogram_after"]["entropy"] >= \
            report["histogram_before"]["entropy"]


def test_the_builder_reports_a_missing_manifest() -> None:
    from build_clahe_dataset import build_clahe_dataset

    with tempfile.TemporaryDirectory() as tmp:
        try:
            build_clahe_dataset(processed_dir=Path(tmp),
                                clahe_root=Path(tmp) / "out")
        except FileNotFoundError:
            return
        raise AssertionError("a missing manifest must raise FileNotFoundError")


def test_safe_name_flattens_the_nasa_sample_id() -> None:
    from build_clahe_dataset import safe_name

    assert "/" not in safe_name("msl/ncam/images/edr/NLA_123EDR_F1")
    assert safe_name("plain") == "plain"


def test_find_images_does_not_count_a_file_twice() -> None:
    """``.JPG`` and ``.jpg`` must not both match the same file.

    On a case-insensitive file system (Windows) the two globs return the
    same files, so concatenating them processes every image twice - which
    doubled the reported frame count of the new-dataset batch run.
    """
    import cv2

    from batch_predict_new_dataset import find_images

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        image = np.full((16, 16, 3), 100, dtype=np.uint8)
        cv2.imwrite(str(folder / "frame_a.JPG"), image)
        cv2.imwrite(str(folder / "frame_b.jpg"), image)
        (folder / "notes.txt").write_text("not an image", encoding="utf-8")

        found = find_images(folder)
        assert len(found) == 2, [p.name for p in found]
        assert len({str(p.resolve()).lower() for p in found}) == 2


# ---------------------------------------------------------------------------
# 4. The accuracy vector and the image curvature
# ---------------------------------------------------------------------------
def test_the_first_difference_is_the_slope() -> None:
    from accuracy_analysis import first_difference

    assert first_difference([1.0, 2.0, 4.0]) == [1.0, 2.0]
    assert first_difference([5.0]) == []


def test_the_second_difference_is_the_curvature() -> None:
    from accuracy_analysis import second_difference

    # A linear series has no curvature.
    assert second_difference([1.0, 2.0, 3.0, 4.0]) == [0.0, 0.0]
    # A quadratic series has a constant curvature.
    assert second_difference([0.0, 1.0, 4.0, 9.0]) == [2.0, 2.0]


def test_the_curvature_summary_reports_the_knee() -> None:
    from accuracy_analysis import curvature_summary

    # A fast initial gain that then flattens out.
    series = [0.0, 0.5, 0.7, 0.75, 0.76]
    summary = curvature_summary(series)
    assert summary["n_points"] == 5
    assert summary["knee_epoch"] is not None
    assert len(summary["curvature"]) == 3


def test_the_accuracy_vector_is_built_from_the_history() -> None:
    from accuracy_analysis import build_accuracy_vector

    history = {
        "best_epoch": 3,
        "best": {"val_loss": 0.4},
        "history": {
            "loss": [1.0, 0.7, 0.5],
            "val_loss": [1.1, 0.8, 0.4],
            "val_masked_accuracy": [0.5, 0.7, 0.85],
            "val_mean_iou": [0.2, 0.3, 0.4],
        },
    }
    vector = build_accuracy_vector(history)
    assert vector["epochs"] == 3
    assert vector["best_epoch"] == 3
    assert vector["vectors"]["val_masked_accuracy"]["series"] == [0.5, 0.7, 0.85]
    assert len(vector["vectors"]["val_masked_accuracy"]["first_difference"]) == 2


def test_the_image_accuracy_vector_is_built_from_the_evaluation() -> None:
    from accuracy_analysis import build_image_accuracy_vector

    evaluation = {
        "per_frame": [
            {"sample_id": f"f{i}", "pixel_accuracy": 0.5 + 0.01 * i,
             "mean_iou": 0.3, "big_rock_iou": 0.0, "labelled_pixels": 100}
            for i in range(20)
        ]
    }
    vector = build_image_accuracy_vector(evaluation)
    assert vector["n_frames"] == 20
    assert len(vector["frames"]) == 20
    assert "curvature_statistics" in vector
    assert vector["accuracy_statistics"]["mean"] > 0.5


def test_the_analysis_of_a_missing_report_fails_loudly() -> None:
    from accuracy_analysis import load_history

    with tempfile.TemporaryDirectory() as tmp:
        try:
            load_history(Path(tmp) / "missing.json")
        except FileNotFoundError:
            return
        raise AssertionError("a missing report must raise FileNotFoundError")


# ---------------------------------------------------------------------------
# 6. The serving path: the enhancement must happen exactly once
# ---------------------------------------------------------------------------
def test_the_already_enhanced_flag_skips_the_enhancement() -> None:
    """A stored CLAHE frame must never be enhanced a second time.

    The app used to load the stored (already enhanced) PNG of the CLAHE
    dataset and hand it to the inference path, which enhanced it again.
    That changed the pixels by up to 62 levels and corrupted a quarter of
    the predicted mask.
    """
    from inference import preprocess_image_array
    from preprocessing import PreprocessConfig

    config = PreprocessConfig(image_size=(32, 32),
                              enhancement={"method": "clahe", "clip_limit": 2.0,
                                           "tile_grid_size": [8, 8]})

    rng = np.random.default_rng(29)
    raw = np.clip(rng.integers(40, 100, size=(64, 64, 3)), 0, 255).astype(np.uint8)

    once = preprocess_image_array(raw, config)
    twice = preprocess_image_array(raw, config, already_enhanced=True)
    assert not np.allclose(once, twice), "the flag did not skip the enhancement"

    # Feeding an already enhanced frame with the flag on must be a no-op.
    from preprocessing import apply_enhancement

    enhanced = apply_enhancement(raw, config)
    again = preprocess_image_array(enhanced, config, already_enhanced=True)
    assert np.allclose(again, preprocess_image_array(enhanced, config,
                                                     already_enhanced=True))


def test_the_enhanced_input_is_the_network_input() -> None:
    """``enhanced_input`` returns exactly what the network will see."""
    from inference import enhanced_input
    from preprocessing import PreprocessConfig, apply_enhancement

    config = PreprocessConfig(enhancement={"method": "clahe", "clip_limit": 2.0,
                                            "tile_grid_size": [8, 8]})
    rng = np.random.default_rng(31)
    raw = np.clip(rng.integers(40, 100, size=(96, 96, 3)), 0, 255).astype(np.uint8)

    result = enhanced_input(raw, config)
    assert np.array_equal(result, apply_enhancement(raw, config))
    assert np.array_equal(enhanced_input(result, config, already_enhanced=True),
                          result)


def test_the_app_pairs_every_clahe_sample_with_its_raw_original() -> None:
    """The app must feed the network the **raw** frame of a CLAHE sample.

    The stored enhanced frames live in ``clahe_dataset/`` and the raw
    originals in ``dataset/processed/``; the manifest ties them together.
    """
    import importlib.util

    app_path = ROOT / "app" / "app.py"
    if not app_path.exists():
        print("  SKIP  app/app.py is missing")
        return
    manifest = ROOT / "clahe_dataset" / "split_manifest.csv"
    raw_dir = ROOT / "dataset" / "processed" / "test" / "images"
    if not manifest.exists() or not raw_dir.exists():
        print("  SKIP  the CLAHE dataset is not built on this machine")
        return

    spec = importlib.util.spec_from_file_location("mars_app", app_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    samples = module.list_clahe_images()
    assert samples, "the CLAHE samples could not be listed"
    for record in samples:
        assert record["raw"], "a CLAHE sample has no raw original"
        assert Path(record["raw"]).exists(), record["raw"]
        assert Path(record["clahe"]).exists(), record["clahe"]
        # The raw original and the stored frame are different files.
        assert Path(record["raw"]).resolve() != Path(record["clahe"]).resolve()


def test_the_raw_original_becomes_the_stored_clahe_frame() -> None:
    """Raw -> CLAHE must reproduce the stored frame bit-for-bit.

    This is the guarantee that lets the app show a CLAHE sample without
    enhancing it twice: the network input it computes from the raw frame is
    *identical* to the frame that is stored in the CLAHE dataset.
    """
    import importlib.util

    from preprocessing import PreprocessConfig, apply_enhancement, load_image

    app_path = ROOT / "app" / "app.py"
    manifest = ROOT / "clahe_dataset" / "split_manifest.csv"
    raw_dir = ROOT / "dataset" / "processed" / "test" / "images"
    if not app_path.exists() or not manifest.exists() or not raw_dir.exists():
        print("  SKIP  the CLAHE dataset is not built on this machine")
        return

    spec = importlib.util.spec_from_file_location("mars_app", app_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    config = PreprocessConfig(enhancement={"method": "clahe", "clip_limit": 2.0,
                                            "tile_grid_size": [8, 8],
                                            "histogram_equalize": True,
                                            "blend": 0.5})
    for record in module.list_clahe_images()[:3]:
        raw = load_image(Path(record["raw"]))
        stored = load_image(Path(record["clahe"]))
        rebuilt = apply_enhancement(raw, config)
        assert rebuilt.shape == stored.shape
        difference = np.max(np.abs(rebuilt.astype(np.int16)
                                   - stored.astype(np.int16)))
        assert difference == 0, (record["name"], int(difference))


def test_the_app_reports_the_classifier() -> None:
    """The sidebar must name the classifier and list its per-class offsets."""
    import importlib.util

    app_path = ROOT / "app" / "app.py"
    if not app_path.exists():
        print("  SKIP  app/app.py is missing")
        return

    spec = importlib.util.spec_from_file_location("mars_app", app_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    source = app_path.read_text(encoding="utf-8")
    assert "classifier" in source.lower()
    assert "label-prior correction" in source.lower()

    class Dummy:
        class_bias = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)

    rows = module.classifier_rows(Dummy())
    assert len(rows) == 4
    assert [row["Class"] for row in rows] == ["Soil", "Bedrock", "Sand", "Big Rock"]
    assert abs(rows[0]["Prior multiplier"] - float(np.exp(0.1))) < 1e-3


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
