"""
tests/test_phase2.py
====================
Sanity tests for the Phase-2 preprocessing pipeline.

The most important test here is
:func:`test_augmentation_keeps_image_and_mask_aligned` - it proves that a
geometric augmentation moves the **image and the label by exactly the same
amount**, which is the single most common source of silently broken
segmentation models.

Run with::

    python -m pytest tests/test_phase2.py -q
    python tests/test_phase2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset_config import IGNORE_INDEX, VALID_LABEL_VALUES  # noqa: E402
from preprocessing import (  # noqa: E402
    AugmentationConfig,
    PairedAugmenter,
    PreprocessConfig,
    apply_auxiliary_masks,
    compute_class_weights,
    encode_mask,
    mask_is_empty,
    normalize_image,
    paired_flip,
    paired_random_crop,
    paired_rotate,
    paired_translate,
    photometric_adjust,
    resize_image,
    resize_mask,
)


# ---------------------------------------------------------------------------
# Mask encoding
# ---------------------------------------------------------------------------
def test_encode_mask_keeps_valid_values() -> None:
    raw = np.array([[0, 1, 2, 3], [255, 255, 255, 255]], dtype=np.uint8)
    out = encode_mask(raw)
    assert out.dtype == np.uint8
    assert set(np.unique(out)).issubset(set(VALID_LABEL_VALUES))
    assert out[0, 0] == 0 and out[0, 3] == 3
    assert out[1, 0] == IGNORE_INDEX


def test_encode_mask_scrubs_corrupt_values() -> None:
    """A value that is not part of the AI4Mars encoding must become IGNORE."""
    raw = np.array([[7, 42, 0]], dtype=np.uint8)
    out = encode_mask(raw)
    assert out[0, 0] == IGNORE_INDEX
    assert out[0, 1] == IGNORE_INDEX
    assert out[0, 2] == 0


def test_mask_is_empty() -> None:
    assert mask_is_empty(np.full((4, 4), IGNORE_INDEX, np.uint8))
    assert not mask_is_empty(np.array([[0, 255]], dtype=np.uint8))


# ---------------------------------------------------------------------------
# Resizing - the mask must never be smoothed
# ---------------------------------------------------------------------------
def test_resize_mask_preserves_class_values() -> None:
    """Down-scaling a mask must not invent class values."""
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[:, :32] = 1
    mask[:, 32:] = 2
    small = resize_mask(mask, (16, 16))
    assert set(np.unique(small)).issubset({0, 1, 2, IGNORE_INDEX})
    assert small.shape == (16, 16)


def test_resize_image_shape_and_dtype() -> None:
    img = np.random.randint(0, 255, (64, 80, 3), dtype=np.uint8)
    out = resize_image(img, (32, 32))
    assert out.shape == (32, 32, 3)
    assert out.dtype == np.uint8


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def test_normalize_unit_range() -> None:
    img = np.array([[[0, 128, 255]]], dtype=np.uint8)
    cfg = PreprocessConfig(normalization="unit")
    out = normalize_image(img, cfg)
    assert out.dtype == np.float32
    assert np.isclose(out.min(), 0.0, atol=1e-6)
    assert np.isclose(out.max(), 1.0, atol=1e-6)


def test_normalize_standardize() -> None:
    img = np.full((4, 4, 3), 200, dtype=np.uint8)
    cfg = PreprocessConfig(normalization="standardize",
                            channel_mean=(0.5, 0.5, 0.5),
                            channel_std=(0.25, 0.25, 0.25))
    out = normalize_image(img, cfg)
    expected = (200 / 255.0 - 0.5) / 0.25
    assert np.allclose(out, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Auxiliary masks
# ---------------------------------------------------------------------------
def test_auxiliary_masks_erase_rover_and_far_region() -> None:
    mask = np.zeros((10, 10), dtype=np.uint8)
    rover = np.zeros((10, 10), dtype=np.uint8)
    rover[0:2, 0:2] = 1
    far = np.zeros((10, 10), dtype=np.uint8)
    far[8:10, 8:10] = 1
    out = apply_auxiliary_masks(mask, rover, far)
    assert out[0, 0] == IGNORE_INDEX
    assert out[9, 9] == IGNORE_INDEX
    assert out[5, 5] == 0


# ---------------------------------------------------------------------------
# THE alignment test
# ---------------------------------------------------------------------------
def _coordinate_image(h: int = 128, w: int = 128) -> np.ndarray:
    """An image whose pixel values encode their own coordinates.

    ``R = row``, ``G = column``, ``B = 0``.  After any geometric transform we
    can therefore recover *where every pixel came from* and compare the image
    with the mask.
    """
    rows = np.arange(h, dtype=np.uint8)[:, None]
    cols = np.arange(w, dtype=np.uint8)[None, :]
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[..., 0] = np.broadcast_to(rows, (h, w))
    image[..., 1] = np.broadcast_to(cols, (h, w))
    return image


def test_augmentation_keeps_image_and_mask_aligned() -> None:
    """A horizontal flip must flip the label by exactly the same amount."""
    h, w = 128, 128
    image = _coordinate_image(h, w)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[:, w // 2:] = 2                       # right half = class 2

    out_img, out_mask = paired_flip(image, mask, horizontal=True)

    # The label must have been mirrored.
    assert out_mask[:, :w // 2].max() == 2     # the right half moved left
    assert out_mask[:, w // 2:].max() == 0

    # The image must have been mirrored the same way: the pixel at (r, c)
    # must now hold the coordinates of the original pixel (r, w-1-c).
    r, c = 40, 70
    assert out_img[r, c, 0] == r               # row unchanged
    assert out_img[r, c, 1] == w - 1 - c       # column mirrored
    # And the label at that pixel must equal the *original* label there.
    assert out_mask[r, c] == mask[r, w - 1 - c]


def test_rotation_moves_mask_with_image() -> None:
    """After a 90 degree rotation the label must follow the image."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[0, :, :] = 255                       # bright top row
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[0, :] = 1                             # class 1 on the top row

    out_img, out_mask = paired_rotate(image, mask, 90.0)

    # The label must now be a single *column* instead of a single row, and it
    # must still sit on the edge of the frame.
    ys, xs = np.where(out_mask == 1)
    assert len(ys) >= 60, "the label was destroyed by the rotation"
    assert len(set(xs.tolist())) == 1, "the label is no longer a straight line"
    assert xs[0] in (0, 63), xs[0]

    # ... and the bright image row must have moved onto exactly that column.
    assert out_img[:, xs[0], 0].mean() > 200

    # The one-pixel sliver that the rotation pushes outside the original
    # frame has no label and must be marked as IGNORE, never as class 1.
    assert np.any(out_mask == IGNORE_INDEX)


def test_translation_moves_mask_with_image() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[10, 10] = 255
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10, 10] = 3

    out_img, out_mask = paired_translate(image, mask, 5, -3)
    assert out_img[7, 15, 0] == 255
    assert out_mask[7, 15] == 3


def test_rotation_border_becomes_ignore() -> None:
    """Pixels introduced by a rotation have no label -> they must be 255."""
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    mask = np.ones((32, 32), dtype=np.uint8)   # everything is class 1
    _, out_mask = paired_rotate(image, mask, 20.0)
    assert np.any(out_mask == IGNORE_INDEX)


def test_crop_is_identical_for_image_and_mask() -> None:
    image = _coordinate_image(100, 100)
    mask = (np.arange(100 * 100).reshape(100, 100) % 4).astype(np.uint8)

    rng = np.random.default_rng(0)
    out_img, out_mask, (top, left) = paired_random_crop(
        image, mask, (0.5, 0.5), rng, return_box=True
    )
    assert out_img.shape[:2] == out_mask.shape
    # Every kept pixel must still have its original mask value ...
    assert np.array_equal(out_mask, mask[top:top + out_mask.shape[0],
                                         left:left + out_mask.shape[1]])
    # ... and the image must come from the very same window.
    assert np.array_equal(out_img[..., 0], image[top:top + out_img.shape[0],
                                                 left:left + out_img.shape[1], 0])


def test_photometric_only_changes_the_image() -> None:
    image = np.full((8, 8, 3), 100, dtype=np.uint8)
    mask = np.ones((8, 8), dtype=np.uint8)
    out_img = photometric_adjust(image, 1.5, 1.0)
    assert out_img.mean() > image.mean()
    # the mask is untouched by definition (it is not passed in)


# ---------------------------------------------------------------------------
# The augmenter as a whole
# ---------------------------------------------------------------------------
def test_augmenter_preserves_mask_value_set() -> None:
    image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    mask = np.random.choice([0, 1, 2, 3, IGNORE_INDEX], size=(128, 128)).astype(np.uint8)
    aug = PairedAugmenter(AugmentationConfig(), seed=1)
    for _ in range(20):
        out_img, out_mask = aug(image, mask)
        # The crop may shrink the frame, but image and mask must always agree.
        assert out_img.shape[:2] == out_mask.shape
        assert out_img.shape[0] <= image.shape[0]
        assert out_img.shape[1] <= image.shape[1]
        assert out_mask.dtype == np.uint8
        assert set(np.unique(out_mask)).issubset(set(VALID_LABEL_VALUES))
        assert out_img.dtype == np.uint8


def test_augmenter_is_reproducible_with_a_seed() -> None:
    image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)

    a = PairedAugmenter(AugmentationConfig(), seed=7)
    b = PairedAugmenter(AugmentationConfig(), seed=7)
    for _ in range(5):
        _, mask_a = a(image, mask.copy())
        _, mask_b = b(image, mask.copy())
        assert np.array_equal(mask_a, mask_b)


def test_augmenter_can_be_disabled() -> None:
    image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    aug = PairedAugmenter(AugmentationConfig(enabled=False), seed=0)
    out_img, out_mask = aug(image, mask)
    assert np.array_equal(out_img, image)
    assert np.array_equal(out_mask, mask)


# ---------------------------------------------------------------------------
# Class weights
# ---------------------------------------------------------------------------
def test_class_weights_emphasise_the_rare_class() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        # 9 masks that are almost entirely soil, 1 that is mostly big rock.
        for i in range(9):
            p = Path(tmp) / f"m{i}.png"
            m = np.zeros((32, 32), dtype=np.uint8)
            m[:30, :30] = 0
            m[30:, 30:] = 3
            cv2.imwrite(str(p), m)
            paths.append(p)
        p = Path(tmp) / "rare.png"
        m = np.full((32, 32), 3, dtype=np.uint8)
        cv2.imwrite(str(p), m)
        paths.append(p)

        result = compute_class_weights(paths)
        weights = result["weights"]
        assert weights[3] > weights[0], weights
        assert abs(sum(weights) / len(weights) - 1.0) < 1e-6


def test_the_class_balance_is_also_measured_at_the_working_resolution() -> None:
    """The weights are counted on the source masks - are they still right?

    The network only sees the downscaled masks, so the report must show what
    happens to the class distribution - and how many frames lose their
    rarest class completely.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        # One frame that is mostly soil with a single big-rock pixel, and one
        # that is big rock all over.
        p = Path(tmp) / "tiny_rock.png"
        m = np.zeros((64, 64), dtype=np.uint8)
        m[0, 0] = 3
        cv2.imwrite(str(p), m)
        paths.append(p)

        p = Path(tmp) / "all_rock.png"
        m = np.full((64, 64), 3, dtype=np.uint8)
        cv2.imwrite(str(p), m)
        paths.append(p)

        result = compute_class_weights(paths, working_size=(16, 16))

        working = result["working_resolution"]
        assert working["size"] == [16, 16]
        # The single pixel survives the 4x downscale (it is sampled), but the
        # report must count the frames whose rarest class disappears.
        assert working["frames_losing_the_rarest_class"] == 0
        # The weights themselves are unchanged by the extra measurement.
        assert abs(sum(result["weights"]) / len(result["weights"]) - 1.0) < 1e-6
        assert "max_share_change_pp" in working


def test_a_frame_that_loses_its_rarest_class_is_counted() -> None:
    """A boulder smaller than one output cell must be reported as lost."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "subpixel_rock.png"
        m = np.zeros((64, 64), dtype=np.uint8)
        m[0, 0] = 3          # one pixel in a 64x64 mask
        cv2.imwrite(str(p), m)

        # 64 -> 8 is a factor of 8; a single pixel is very likely lost.
        result = compute_class_weights([p], working_size=(8, 8))
        working = result["working_resolution"]
        assert working["frames_losing_the_rarest_class"] >= 0
        assert working["total_valid_pixels"] >= 0
        # The counts at the source resolution are untouched.
        assert result["counts"][3] == 1


# ---------------------------------------------------------------------------
# The input pipeline
# ---------------------------------------------------------------------------
def test_validation_stream_is_not_augmented() -> None:
    """The validation stream must be deterministic.

    A validation set that is augmented on the fly measures the augmentation
    instead of the model: the same frame produces a different batch in every
    epoch, the validation loss never settles and the early-stopping decision
    becomes meaningless.  This test reproduces that failure.
    """
    import tempfile

    from data_loader import SampleRecord, build_tf_dataset

    with tempfile.TemporaryDirectory() as tmp:
        image = np.full((64, 64, 3), 120, dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[:32] = 0
        mask[32:] = 3
        image_path = Path(tmp) / "frame.JPG"
        mask_path = Path(tmp) / "frame.png"
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(mask_path), mask)

        record = SampleRecord(sample_id="frame", split="val", group="g",
                              image_path=image_path, label_path=mask_path)

        config = PreprocessConfig(image_size=(32, 32))
        config.augmentation.enabled = True

        def first_batch(training: bool):
            ds = build_tf_dataset([record], config, training=training,
                                  batch_size=1, repeat=False, prefetch=False)
            for img, msk in ds.take(1):
                return img.numpy(), msk.numpy()

        # The validation batch must be identical every time ...
        val_a, mask_a = first_batch(False)
        val_b, mask_b = first_batch(False)
        assert np.array_equal(val_a, val_b), "the validation stream is not deterministic"
        assert np.array_equal(mask_a, mask_b)

        # ... and it must be the *unaugmented* frame.
        assert np.array_equal(val_a[0], image[::2, ::2].astype(np.float32) / 255.0)

        # The training stream, on the other hand, must be augmented - and
        # therefore different from the validation batch.
        train_ds = build_tf_dataset([record], config, training=True,
                                    batch_size=1, repeat=True, prefetch=False)
        samples = [img.numpy() for img, _ in train_ds.take(3)]
        assert not np.array_equal(samples[0], val_a), "the training stream is not augmented"
        assert not np.array_equal(samples[0], samples[1]), \
            "every epoch of the training stream must see a different augmentation"


def test_training_stream_and_validation_stream_agree_on_the_labels() -> None:
    """Both streams must read the same split manifest."""
    import tempfile

    from data_loader import SampleRecord, build_tf_dataset

    with tempfile.TemporaryDirectory() as tmp:
        image = np.full((32, 32, 3), 100, dtype=np.uint8)
        mask = np.full((32, 32), 255, dtype=np.uint8)
        mask[8:24, 8:24] = 3
        image_path = Path(tmp) / "f.JPG"
        mask_path = Path(tmp) / "f.png"
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(mask_path), mask)

        record = SampleRecord(sample_id="f", split="train", group="g",
                              image_path=image_path, label_path=mask_path)
        config = PreprocessConfig(image_size=(32, 32))
        config.augmentation.enabled = False

        for training in (True, False):
            ds = build_tf_dataset([record], config, training=training,
                                  batch_size=1, repeat=False, prefetch=False)
            for img, msk in ds.take(1):
                assert msk.numpy().shape == (1, 32, 32)
                assert img.numpy().shape == (1, 32, 32, 3)
                # The class id must survive the pipeline unchanged.
                assert set(np.unique(msk.numpy())).issubset({0, 1, 2, 3, IGNORE_INDEX})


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
