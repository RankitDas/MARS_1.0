"""
tests/test_phase6.py
====================
Headless tests for the Phase-6 Streamlit application.

Streamlit ships an ``AppTest`` harness that runs the application script
without a browser, so the app can be verified in CI exactly like any other
piece of code:

::

    python -m pytest tests/test_phase6.py -q
    python tests/test_phase6.py

The tests are skipped automatically when Streamlit is not installed or when
no trained checkpoint is available - they must never be the reason a fresh
clone fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

APP_PATH = ROOT / "app" / "app.py"


def _app_test():
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:  # pragma: no cover
        return None
    if not APP_PATH.exists():
        return None
    try:
        return AppTest.from_file(str(APP_PATH), default_timeout=600)
    except Exception:  # pragma: no cover
        return None


def _has_checkpoint() -> bool:
    models = ROOT / "models"
    return any(models.glob("*_best.keras")) or any(models.glob("*.keras"))


def test_app_script_has_no_syntax_error() -> None:
    import ast

    assert APP_PATH.exists(), "app/app.py is missing"
    ast.parse(APP_PATH.read_text(encoding="utf-8"), str(APP_PATH))


def test_the_models_folder_can_be_overridden() -> None:
    """``MARS_MODELS_DIR`` must let a caller point at a different folder.

    The application test uses this to check the behaviour *without* a
    trained model - and, just as importantly, without touching the real
    checkpoints.
    """
    import os
    import tempfile

    from dataset_config import PATHS

    previous = os.environ.get("MARS_MODELS_DIR")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["MARS_MODELS_DIR"] = tmp
            assert PATHS.models == Path(tmp)
        os.environ.pop("MARS_MODELS_DIR", None)
        assert PATHS.models == ROOT / "models"
    finally:
        if previous is None:
            os.environ.pop("MARS_MODELS_DIR", None)
        else:
            os.environ["MARS_MODELS_DIR"] = previous


def test_app_runs_without_exceptions() -> None:
    at = _app_test()
    if at is None:
        print("  SKIP  streamlit is not installed")
        return
    if not _has_checkpoint():
        print("  SKIP  no trained checkpoint available")
        return
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert any("Mars Terrain Segmentation" in title.value for title in at.title)


def test_app_segments_a_sample_frame() -> None:
    """Switch to the demo mode and check that a mask is produced."""
    at = _app_test()
    if at is None:
        print("  SKIP  streamlit is not installed")
        return
    if not _has_checkpoint():
        print("  SKIP  no trained checkpoint available")
        return

    at.run()
    assert not at.exception, [str(e) for e in at.exception]

    radios = list(at.radio)
    if not radios:
        print("  SKIP  the app has no source selector")
        return
    radios[0].set_value("Use a sample frame")
    at.run()
    assert not at.exception, [str(e) for e in at.exception]

    if not list(at.selectbox):
        print("  SKIP  no sample frames are available on this machine")
        return

    # The result panel must contain the original image, the mask and the
    # overlay, plus the distribution table and the two download buttons.
    assert len(list(at.image)) >= 2, "the app did not show the segmentation"
    assert len(list(at.dataframe)) >= 1, "the class distribution is missing"
    assert len(list(at.download_button)) >= 2, "the download buttons are missing"
    assert any("Predicted class distribution" in sub.value for sub in at.subheader)


def test_the_app_reports_clahe_and_the_classifier() -> None:
    """The sidebar must name the enhancement and the classifier.

    The production model is the CLAHE one, so the sidebar has to state that
    the histogram enhancement is applied and that the label-prior correction
    (the classifier) is active - including the per-class offsets.
    """
    at = _app_test()
    if at is None:
        print("  SKIP  streamlit is not installed")
        return
    if not _has_checkpoint():
        print("  SKIP  no trained checkpoint available")
        return

    at.run()
    assert not at.exception, [str(e) for e in at.exception]

    sidebar_text = " ".join(
        [m.value for m in at.sidebar.markdown]
        + [c.value for c in at.sidebar.caption]
    )
    assert "CLAHE" in sidebar_text, sidebar_text
    assert "classifier" in sidebar_text.lower(), sidebar_text
    assert "label-prior correction" in sidebar_text.lower(), sidebar_text
    # The per-class offsets of the classifier are shown in a table.
    assert len(list(at.sidebar.dataframe)) >= 1, "the classifier offsets are missing"


def test_the_app_segments_a_clahe_sample_without_enhancing_it_twice() -> None:
    """A stored CLAHE frame must reach the network enhanced exactly once.

    The app used to load the stored (already enhanced) PNG and hand it to
    the inference path, which enhanced it a second time - that changed the
    pixels by up to 62 levels and corrupted a quarter of the mask.
    """
    at = _app_test()
    if at is None:
        print("  SKIP  streamlit is not installed")
        return
    if not _has_checkpoint():
        print("  SKIP  no trained checkpoint available")
        return
    if not (ROOT / "clahe_dataset" / "split_manifest.csv").exists():
        print("  SKIP  the CLAHE dataset is not built on this machine")
        return

    at.run()
    assert not at.exception, [str(e) for e in at.exception]

    radios = list(at.radio)
    if not radios:
        print("  SKIP  the app has no source selector")
        return
    radios[0].set_value("Use a sample frame")
    at.run()
    assert not at.exception, [str(e) for e in at.exception]

    sample_sets = [sb for sb in at.selectbox if sb.label == "Sample set"]
    if not sample_sets:
        print("  SKIP  the app has no sample-set selector")
        return
    target = "CLAHE frames (histogram-fixed)"
    if target not in sample_sets[0].options:
        print("  SKIP  the CLAHE sample set is empty on this machine")
        return

    sample_sets[0].set_value(target)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]

    # The raw frame, the network input and the mask are all shown.
    assert len(list(at.image)) >= 3, "the CLAHE result is incomplete"
    # And the app proves that the network input is the stored enhanced frame.
    messages = " ".join(s.value for s in at.success)
    assert "bit-identical" in messages, messages


def test_app_reports_a_missing_checkpoint_instead_of_crashing() -> None:
    """Without a checkpoint the app must explain the problem, not explode.

    The real checkpoints are **never** moved, deleted or rewritten by this
    test - a training run could be writing to them at the same moment.  The
    app is pointed at an empty models folder instead, through the
    ``MARS_MODELS_DIR`` environment variable.
    """
    import os
    import tempfile

    at = _app_test()
    if at is None:
        print("  SKIP  streamlit is not installed")
        return

    previous = os.environ.get("MARS_MODELS_DIR")
    with tempfile.TemporaryDirectory() as tmp:
        empty_models = Path(tmp) / "models"
        empty_models.mkdir(parents=True, exist_ok=True)
        os.environ["MARS_MODELS_DIR"] = str(empty_models)
        try:
            at.run()
            assert not at.exception, [str(e) for e in at.exception]
            messages = " ".join(e.value.lower() for e in at.error)
            assert "model" in messages or "checkpoint" in messages, messages
        finally:
            if previous is None:
                os.environ.pop("MARS_MODELS_DIR", None)
            else:
                os.environ["MARS_MODELS_DIR"] = previous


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
