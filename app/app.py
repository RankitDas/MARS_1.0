"""
app.py
======

Phase 6 - the Streamlit web application.

The app loads the trained U-Net checkpoint, runs it on an uploaded Mars image
and shows the predicted terrain mask next to the original picture.

Design rules
------------
* The app never re-implements the preprocessing - it calls
  :func:`src.inference.predict_array`, which is the exact code path that the
  evaluation script uses, so what the user sees is what was measured.
* The palette comes from :mod:`src.dataset_config` / :mod:`src.visualize`, so
  the colours can never drift away from the ones used in the report.
* If no checkpoint is available the app explains exactly how to create one
  instead of crashing.
* The checkpoint decides its own resolution.  ``models/preprocessing_config.json``
  is written by the training script at the *end* of a run, so it can briefly
  be out of date while a new run is training.  When the config and the
  checkpoint disagree, the app uses the checkpoint's input shape and says so
  in the log - a wrong resolution would make every prediction meaningless.
* The models folder can be moved with the environment variable
  ``MARS_MODELS_DIR``, which is what the headless test uses to check the
  behaviour without a trained model (without ever touching the real
  checkpoints).
* The percentages in the class-distribution table are over the whole frame.
  The evaluation report counts only labelled pixels.  Both are correct for
  their purpose; the comparison is in ``../docs/PHASE6_7_APPLICATION_AND_INFERENCE_REPORT.md`` §3.4.
* Test-time augmentation (horizontal flip) is opt-in via the sidebar checkbox;
  measured ≈+0.02 mIoU for 2× cost.
* Label-prior correction is loaded from ``models/<run>_calibration.json`` when
  present; the sidebar reports whether it is applied and lists the per-class
  log-prior offsets of the classifier.
* The histogram enhancement of the selected run is applied automatically: a
  model trained on the CLAHE dataset receives a CLAHE-enhanced frame, an
  ordinary model receives the raw upload.
* The app **always hands the network a raw frame** and lets the inference path
  apply exactly the enhancement the selected run needs.  The stored CLAHE
  frames of ``clahe_dataset/`` are therefore never fed to the network a
  second time (which would enhance them twice) and never reach a model that
  was trained on raw frames.  A CLAHE sample is paired with its raw original
  through ``clahe_dataset/split_manifest.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

# Make ``src/`` importable when the app is started with ``streamlit run app/app.py``.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from dataset_config import (  # noqa: E402
    CLASS_ID_TO_HEX,
    CLASS_ID_TO_NAME,
    IGNORE_INDEX,
    NUM_CLASSES,
    PATHS,
    TERRAIN_CLASSES,
)
from visualize import mask_to_color, overlay_mask  # noqa: E402

st.set_page_config(
    page_title="Mars Terrain Segmentation",
    page_icon="🪐",
    layout="wide",
)

ACCEPTED_TYPES = ["jpg", "jpeg", "png", "bmp", "tif", "tiff"]
MIN_SIZE = 64  # pixels - anything smaller has no usable texture


def _width_kwargs() -> dict:
    """Streamlit renamed ``use_container_width`` to ``width`` in 1.45.

    The project supports ``streamlit>=1.37``, so both spellings are handled
    to avoid a deprecation warning on new versions and a crash on old ones.
    """
    try:
        major, minor = (int(part) for part in st.__version__.split(".")[:2])
        if (major, minor) >= (1, 45):
            return {"width": "stretch"}
    except Exception:  # pragma: no cover - defensive
        pass
    return {"use_container_width": True}


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_bundle(run_name: str = ""):
    """Load the checkpoint once and reuse it for every request."""
    from inference import load_bundle as _load

    return _load(PATHS.models, run_name=run_name)


@st.cache_data(show_spinner=False)
def list_runs() -> list:
    """The runs that have a checkpoint in the models folder."""
    from inference import list_runs as _list

    return _list(PATHS.models)


@st.cache_data(show_spinner=False)
def list_demo_images() -> list:
    """Sample frames from the processed test split (for the demo mode).

    Every entry is a record with the **raw** frame, the (optional) stored
    enhanced frame and the label shown in the picker.
    """
    images_dir = PATHS.processed / "test" / "images"
    if not images_dir.exists():
        return []
    records = [
        {"raw": str(p), "clahe": None, "name": p.name}
        for p in sorted(images_dir.glob("*"))[:60]
    ]
    return records


@st.cache_data(show_spinner=False)
def list_clahe_images() -> list:
    """CLAHE test frames, each paired with the raw frame it was made from.

    The CLAHE dataset stores the *enhanced* frames, but the app must never
    feed an enhanced frame to the network a second time: enhancing it again
    would stretch the histogram twice and the result would no longer match
    the training distribution.  The inference path is the only place where
    the enhancement happens, so the app resolves the **raw** original of
    every stored CLAHE frame and hands that to the network.

    The pairing comes from ``clahe_dataset/split_manifest.csv``: the
    ``sample_id`` of a row is the NASA identifier of the original frame, and
    the processed test split stores that frame under the same stem.
    """
    clahe_dir = PATHS.root / "clahe_dataset"
    manifest = clahe_dir / "split_manifest.csv"
    raw_dir = PATHS.processed / "test" / "images"
    if not manifest.exists() or not raw_dir.exists():
        return []

    import csv

    raw_by_stem = {p.stem: p for p in raw_dir.iterdir() if p.is_file()}

    records = []
    try:
        with manifest.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if str(row.get("split", "")) != "test":
                    continue
                clahe_path = (PATHS.root
                              / str(row.get("image_path", "")).replace("\\", "/"))
                raw = raw_by_stem.get(Path(str(row.get("sample_id", ""))).name)
                if raw is None or not clahe_path.exists():
                    continue
                records.append({
                    "raw": str(raw),
                    "clahe": str(clahe_path),
                    "name": clahe_path.name,
                })
    except Exception:  # pragma: no cover - a broken manifest must not stop us
        return []

    records.sort(key=lambda record: record["name"])
    return records[:60]


@st.cache_data(show_spinner=False)
def calibration_meta(run_name: str) -> dict:
    """The metadata of the label-prior correction of a run."""
    path = PATHS.models / f"{run_name}_calibration.json"
    if not path.exists():
        return {}
    try:
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # pragma: no cover - defensive
        return {}
    fitted_on = data.get("fitted_on") or {}
    return {
        "estimator": str(data.get("estimator", "unknown")),
        "generated_at": str(data.get("generated_at", "unknown")),
        "split": str(fitted_on.get("split", "unknown")),
        "frames": int(fitted_on.get("frames", 0) or 0),
        "tta": str(data.get("tta", "none")),
    }


def classifier_rows(bundle) -> list:
    """The per-class log-prior offsets of the label-prior correction.

    These are the numbers the classifier adds to the log-probabilities
    before the argmax; ``prior multiplier`` is their exponential, i.e. how
    strongly the class is favoured or suppressed.
    """
    bias = getattr(bundle, "class_bias", None)
    rows = []
    for terrain in TERRAIN_CLASSES:
        offset = float(bias[terrain.class_id]) if bias is not None else 0.0
        rows.append({
            "Class": terrain.name,
            "Log-prior offset": round(offset, 4),
            "Prior multiplier": round(float(np.exp(offset)), 4),
        })
    return rows


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_uploaded_image(uploaded) -> tuple:
    """Decode an uploaded file; returns ``(image, error_message)``."""
    if uploaded is None:
        return None, None
    suffix = Path(uploaded.name).suffix.lower().lstrip(".")
    if suffix not in ACCEPTED_TYPES:
        return None, (f"Unsupported file type '.{suffix}'. "
                      f"Please upload one of: {', '.join(ACCEPTED_TYPES)}")
    try:
        import cv2

        array = cv2.imdecode(np.frombuffer(uploaded.getvalue(), np.uint8),
                             cv2.IMREAD_COLOR)
        if array is None:
            return None, "The uploaded file could not be decoded as an image."
        image = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
    except Exception as exc:  # pragma: no cover - defensive
        return None, f"The uploaded file could not be read ({exc})."

    h, w = image.shape[:2]
    if min(h, w) < MIN_SIZE:
        return None, (f"The image is too small ({w}x{h} px). "
                      f"Please use an image of at least {MIN_SIZE}x{MIN_SIZE} px.")
    return image, None


def mask_to_png_bytes(mask: np.ndarray, colored: bool = False) -> bytes:
    """Encode a class-id mask as a downloadable PNG."""
    import cv2

    array = mask_to_color(mask) if colored else mask
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
                              if colored else array)
    if not ok:  # pragma: no cover - defensive
        raise RuntimeError("Could not encode the mask as PNG.")
    return buffer.tobytes()


def distribution_rows(mask: np.ndarray) -> list:
    """Percentage of pixels per predicted class."""
    total = mask.size
    rows = []
    for terrain in TERRAIN_CLASSES:
        count = int(np.count_nonzero(mask == terrain.class_id))
        rows.append({
            "class": terrain.name,
            "id": terrain.class_id,
            "pixels": count,
            "share": (100.0 * count / total) if total else 0.0,
        })
    return rows


def show_legend() -> None:
    st.markdown("**Terrain legend**")
    for terrain in TERRAIN_CLASSES:
        st.markdown(
            f"<span style='display:inline-block;width:14px;height:14px;"
            f"background:{terrain.hex_color};border:1px solid #888;"
            f"border-radius:3px;margin-right:8px;'></span>"
            f"**{terrain.class_id} - {terrain.name}** - {terrain.description}",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("🪐 Mars Terrain Segmentation")
    st.caption("Semantic segmentation of Martian terrain with a U-Net trained on "
               "the NASA AI4Mars dataset (soil / bedrock / sand / big rock).")

    # ---- sidebar ----------------------------------------------------------
    with st.sidebar:
        st.header("Model")
        # The runs that have a checkpoint.  When there is more than one, the
        # user can compare them; the default is the newest one.
        runs = list_runs()
        selected_run = ""
        if len(runs) > 1:
            # The most recently *finished* run comes first - the training
            # script writes the training config at the end of a run.
            from inference import run_sort_key

            ordered = sorted(
                runs,
                key=lambda r: run_sort_key(
                    PATHS.models, PATHS.models / f"{r}_best.keras"),
                reverse=True,
            )
            selected_run = st.selectbox(
                "Run", ordered, index=0,
                help="The trained checkpoints available in the models folder.")
        elif runs:
            selected_run = runs[0]

        try:
            bundle = load_bundle(selected_run)
            st.success("Checkpoint loaded")
            st.code(str(bundle.checkpoint_path.name), language=None)
            st.markdown(
                f"- run: **{bundle.run_name}**\n"
                f"- working resolution: **{bundle.image_size[0]}x{bundle.image_size[1]} px**\n"
                f"- normalisation: `{bundle.preprocess_config.normalization}`\n"
                f"- classes: {NUM_CLASSES} (NULL pixels are ignored)"
            )

            # ---- histogram enhancement (CLAHE) --------------------------------
            enhancement = str(bundle.preprocess_config.enhancement.get("method", "none"))
            if enhancement == "clahe":
                tile_grid = bundle.preprocess_config.enhancement.get("tile_grid_size", [8, 8])
                st.markdown(
                    "- histogram enhancement: **CLAHE** (clip limit "
                    f"{bundle.preprocess_config.enhancement.get('clip_limit', 2.0)}, "
                    f"tile grid {tile_grid}, histogram equalisation "
                    f"{'on' if bundle.preprocess_config.enhancement.get('histogram_equalize', True) else 'off'}, "
                    f"blend {bundle.preprocess_config.enhancement.get('blend', 0.5)}) "
                    "— applied to your upload before segmentation"
                )
                st.caption(
                    "Trained on the CLAHE dataset (enhancement stored on disk); "
                    "at serving time the enhancement is applied to the raw "
                    "frame at its native resolution, exactly once."
                )
            else:
                st.caption("(no histogram enhancement — the raw NASA frame is the network input)")

            # ---- the classifier (label-prior correction) ----------------------
            if getattr(bundle, "is_calibrated", False):
                st.markdown(
                    "- classifier: **label-prior correction (applied)** — the "
                    "per-class log-prior offsets that compensate for the "
                    "difference between the crowd and the expert annotation "
                    "conventions"
                )
                meta = calibration_meta(bundle.run_name)
                if meta:
                    st.caption(
                        f"estimator `{meta['estimator']}`, fitted on "
                        f"{meta['frames']} frames of the `{meta['split']}` split "
                        f"({meta['generated_at']}), TTA `{meta['tta']}`"
                    )
                st.dataframe(
                    pd.DataFrame(classifier_rows(bundle)),
                    hide_index=True,
                    **_width_kwargs(),
                )
            else:
                st.caption("(no classifier correction — raw network output)")

            if getattr(bundle, "tta", False):
                st.markdown("- test-time augmentation: horizontal flip (2× cost, ≈+0.02 mIoU)")
            else:
                st.caption("(TTA off)")

            # ---- TTA toggle: actually set the bundle flag so model_probabilities picks it up ----
            tta_checkbox = st.checkbox(
                "Enable TTA (horizontal flip)", value=False,
                help="Horizontal flip only; measured ≈+0.02 mIoU for 2× cost")
            # Mutate the loaded bundle so the next predict_array call uses TTA
            bundle.tta = bool(tta_checkbox)

        except Exception as exc:
            bundle = None
            st.error("No trained model found.")
            st.code(str(exc), language=None)
            st.info("Train one with:\n\n`python src/train.py --epochs 30`")

        if bundle is not None:
            st.header("Input")
            source = st.radio("Where does the image come from?",
                              ["Upload a file", "Use a sample frame"])
            uploaded = None
            selected_sample = None
            if source == "Upload a file":
                uploaded = st.file_uploader("Mars image", type=ACCEPTED_TYPES)
            else:
                samples = list_demo_images()
                clahe_samples = list_clahe_images()
                if samples or clahe_samples:
                    options = {
                        "Original frames (raw NASA)": samples,
                        "CLAHE frames (histogram-fixed)": clahe_samples,
                    }
                    group = st.selectbox(
                        "Sample set", list(options.keys()),
                        help="The CLAHE set holds the stored, enhanced frames.")
                    available = options[group]
                    if available:
                        selected_sample = st.selectbox(
                            "Sample frame", available,
                            format_func=lambda record: record["name"])
                    else:
                        st.info("No frames in this set - build the CLAHE dataset first.")
                else:
                    st.info("No sample frames found - run the download and split steps first.")

            st.header("Display")
            alpha = st.slider("Overlay transparency", 0.0, 1.0, 0.55, 0.05)
            show_overlay = st.checkbox("Show the overlay", value=True)

    if bundle is None:
        st.stop()

    # ---- get the image ----------------------------------------------------
    image = None
    source_name = ""
    stored_clahe = None
    if source == "Upload a file":
        if uploaded is None:
            st.info("Upload a Mars image (or switch to a sample frame) to segment it.")
            st.stop()
        image, error = read_uploaded_image(uploaded)
        source_name = uploaded.name
    else:
        if not selected_sample:
            st.stop()
        from preprocessing import load_image

        # The **raw** frame is what goes to the network - the inference path
        # applies the enhancement of the selected run itself, exactly once.
        image = load_image(Path(selected_sample["raw"]))
        source_name = selected_sample["name"]
        stored_clahe = selected_sample.get("clahe")
        error = None

    if error:
        st.error(error)
        st.stop()

    # ---- predict ----------------------------------------------------------
    from inference import enhanced_input, predict_array

    with st.spinner("Segmenting the terrain ..."):
        # The enhancement happens here, at the native resolution, exactly once.
        network_input = enhanced_input(image, bundle.preprocess_config)
        mask = predict_array(bundle, network_input, already_enhanced=True)

    st.success(f"Segmented **{source_name}** "
               f"({image.shape[1]}x{image.shape[0]} px).")

    enhancement_method = str(bundle.preprocess_config.enhancement.get("method", "none"))
    if enhancement_method == "clahe":
        st.caption(
            f"The frame was histogram-enhanced with **CLAHE** before it reached "
            f"the network ({image.shape[1]}x{image.shape[0]} px, native "
            f"resolution), and the result was classified with the "
            f"**{bundle.run_name}** checkpoint"
            + (" and its label-prior correction." if getattr(bundle, "is_calibrated", False)
               else " (no label-prior correction).")
        )

    # ---- results ----------------------------------------------------------
    st.subheader("Result")
    if enhancement_method == "clahe":
        columns = st.columns(3)
    else:
        columns = st.columns(2)
    with columns[0]:
        st.markdown("**Original frame (raw NASA)**")
        st.image(image, **_width_kwargs())
    if enhancement_method == "clahe":
        with columns[1]:
            st.markdown("**Network input (CLAHE-enhanced)**")
            st.image(network_input, **_width_kwargs())
        mask_column = columns[2]
    else:
        mask_column = columns[1]
    with mask_column:
        st.markdown("**Predicted terrain mask**")
        st.image(mask_to_color(mask), **_width_kwargs())

    if show_overlay:
        st.markdown("**Overlay** (on the network input)")
        st.image(overlay_mask(network_input, mask, alpha=alpha), **_width_kwargs())

    # ---- the CLAHE sample check -------------------------------------------
    # When the sample came from the CLAHE dataset the network input can be
    # compared with the stored enhanced frame: they must be identical.
    if stored_clahe:
        try:
            from preprocessing import load_image

            reference = load_image(Path(stored_clahe))
            if reference.shape == network_input.shape:
                difference = int(np.max(np.abs(reference.astype(np.int16)
                                               - network_input.astype(np.int16))))
                if difference == 0:
                    st.success("CLAHE check: the network input is **bit-identical** "
                               "to the stored enhanced frame of the CLAHE dataset "
                               "(max absolute difference 0) - the enhancement is "
                               "applied exactly once.")
                else:
                    st.warning(f"CLAHE check: the network input differs from the "
                               f"stored enhanced frame by up to {difference} levels.")
        except Exception:  # pragma: no cover - defensive
            pass

    # ---- distribution -----------------------------------------------------
    st.subheader("Predicted class distribution")
    rows = distribution_rows(mask)
    st.dataframe(
        {
            "Class": [r["class"] for r in rows],
            "Class id": [r["id"] for r in rows],
            "Pixels": [r["pixels"] for r in rows],
            "Share (%)": [round(r["share"], 2) for r in rows],
        },
        hide_index=True,
        **_width_kwargs(),
    )
    try:
        st.bar_chart(
            pd.DataFrame({
                "Class": [r["class"] for r in rows],
                "Share (%)": [round(r["share"], 2) for r in rows],
            }).set_index("Class")
        )
    except Exception:  # pragma: no cover - pandas is optional for the chart
        st.progress(0.0)

    # ---- downloads --------------------------------------------------------
    st.subheader("Download")
    download_columns = st.columns(2)
    with download_columns[0]:
        st.download_button(
            "Download class-id mask (PNG)",
            data=mask_to_png_bytes(mask, colored=False),
            file_name="terrain_mask_classes.png",
            mime="image/png",
        )
        st.caption("Greyscale: 0 soil, 1 bedrock, 2 sand, 3 big rock.")
    with download_columns[1]:
        st.download_button(
            "Download coloured mask (PNG)",
            data=mask_to_png_bytes(mask, colored=True),
            file_name="terrain_mask_coloured.png",
            mime="image/png",
        )
        st.caption("Uses the project's fixed palette.")

    # ---- legend -----------------------------------------------------------
    st.subheader("Legend")
    show_legend()


if __name__ == "__main__":
    main()
