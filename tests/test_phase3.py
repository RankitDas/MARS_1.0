"""
tests/test_phase3.py
====================
Sanity tests for the Phase-3 U-Net architecture.

The tests here are deliberately about *contracts* rather than about accuracy:

* the network must accept a 4-D image tensor and return one probability per
  terrain class at the **same spatial resolution** (a segmentation model that
  changes the resolution is broken by definition);
* the output must be a valid probability distribution;
* the architecture must be fully described by its config, so that a model can
  be rebuilt from the JSON file next to the checkpoint;
* the input size must be divisible by ``2 ** depth``.

Run with::

    python -m pytest tests/test_phase3.py -q
    python tests/test_phase3.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset_config import NUM_CLASSES  # noqa: E402
from model import (  # noqa: E402
    UNetConfig,
    build_model_from_dict,
    build_unet,
    count_parameters,
    describe_model,
)


def _tf():
    import tensorflow as tf

    return tf


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def test_config_roundtrip() -> None:
    cfg = UNetConfig(base_filters=16, depth=3, dropout=0.1, attention=False)
    data = cfg.to_dict()
    restored = UNetConfig.from_dict(data)
    assert restored.base_filters == 16
    assert restored.depth == 3
    assert restored.dropout == 0.1
    assert restored.attention is False


def test_config_filter_sizes() -> None:
    cfg = UNetConfig(base_filters=32, depth=4)
    assert cfg.filter_sizes() == [32, 64, 128, 256, 512]
    assert cfg.size_divisor == 16


def test_config_rejects_bad_image_size() -> None:
    cfg = UNetConfig(depth=4)
    try:
        cfg.validate((100, 100))
    except ValueError as exc:
        assert "divisible" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("validate() accepted a size that is not a multiple of 16")


def test_describe_model_is_informative() -> None:
    text = describe_model(UNetConfig())
    assert "depth" in text
    assert "attention" in text.lower()


# ---------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------
def test_model_output_shape_matches_input() -> None:
    tf = _tf()
    cfg = UNetConfig(base_filters=8, depth=3)
    model = build_unet(cfg, input_size=(64, 64))
    out = model(tf.random.normal((2, 64, 64, 3)), training=False)
    assert tuple(out.shape) == (2, 64, 64, NUM_CLASSES)


def test_model_output_is_a_probability_distribution() -> None:
    tf = _tf()
    cfg = UNetConfig(base_filters=8, depth=2)
    model = build_unet(cfg, input_size=(32, 32))
    out = model(tf.random.normal((1, 32, 32, 3)), training=False)
    total = tf.reduce_sum(out, axis=-1)
    assert np.allclose(total.numpy(), 1.0, atol=1e-4)
    assert float(tf.reduce_min(out)) >= 0.0


def test_model_is_fully_convolutional() -> None:
    """A model built without a fixed input size accepts any valid resolution."""
    tf = _tf()
    cfg = UNetConfig(base_filters=8, depth=3)
    model = build_unet(cfg)
    for size in (32, 64):
        out = model(tf.random.normal((1, size, size, 3)), training=False)
        assert tuple(out.shape) == (1, size, size, NUM_CLASSES)


def test_model_can_be_rebuilt_from_a_dict() -> None:
    tf = _tf()
    cfg = UNetConfig(base_filters=8, depth=2, attention=False)
    model = build_model_from_dict(cfg.to_dict(), input_size=(32, 32))
    out = model(tf.random.normal((1, 32, 32, 3)), training=False)
    assert tuple(out.shape) == (1, 32, 32, NUM_CLASSES)
    assert count_parameters(model) > 0


def test_parameter_count_scales_with_the_base_filters() -> None:
    small = build_unet(UNetConfig(base_filters=8, depth=3), input_size=(32, 32))
    large = build_unet(UNetConfig(base_filters=16, depth=3), input_size=(32, 32))
    assert count_parameters(large) > count_parameters(small)


def test_attention_gates_are_used_when_enabled() -> None:
    model = build_unet(UNetConfig(base_filters=8, depth=2, attention=True),
                       input_size=(32, 32))
    names = [layer.name for layer in model.layers]
    assert any(name.startswith("att") for name in names)


def test_attention_gates_are_absent_when_disabled() -> None:
    model = build_unet(UNetConfig(base_filters=8, depth=2, attention=False),
                       input_size=(32, 32))
    names = [layer.name for layer in model.layers]
    assert not any(name.startswith("att") for name in names)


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
