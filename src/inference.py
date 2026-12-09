"""
inference.py
============
Phase 5/6 - loading a trained checkpoint and turning images into masks.

This is the module the evaluation script *and* the Streamlit application both
use, so a prediction shown in the app is bit-for-bit the prediction that was
scored in the evaluation report.

The rule that keeps everything consistent:

* the **preprocessing config** (``models/preprocessing_config.json``) is written
  by the training script and describes the exact resolution and normalisation
  the checkpoint was trained with;
* the **model config** (``models/<run>_training_config.json``) describes the
  architecture, so the network can be rebuilt without loading custom objects;
* the image is resized with ``INTER_AREA`` and the resulting mask is resized
  back with ``INTER_NEAREST`` - a class id is never interpolated.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import IGNORE_INDEX, NUM_CLASSES, PATHS  # noqa: E402
from model import UNetConfig, build_unet  # noqa: E402
from preprocessing import (  # noqa: E402
    PreprocessConfig,
    apply_enhancement,
    load_image,
    normalize_image,
    resize_image,
    resize_mask,
)


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------
@dataclass
class ModelBundle:
    """Everything needed to run a trained model."""

    model: object
    preprocess_config: PreprocessConfig
    model_config: UNetConfig
    checkpoint_path: Path
    run_name: str = ""
    class_bias: Optional[np.ndarray] = None
    tta: bool = False

    @property
    def image_size(self) -> Tuple[int, int]:
        return self.preprocess_config.image_size

    @property
    def is_calibrated(self) -> bool:
        """True when a label-prior correction is applied."""
        return self.class_bias is not None and bool(np.any(self.class_bias != 0.0))


def run_sort_key(models_dir: Path, path: Path) -> Tuple[float, float, str]:
    """How to rank a checkpoint when several runs are available.

    The **training config** is the reliable clock: the training script writes
    ``<run>_training_config.json`` at the *end* of a run, while the best
    checkpoint is only rewritten when the validation loss improves.  Ranking
    by the config therefore identifies the most recent *completed* run even
    when the checkpoint file itself is older.

    The checkpoint's own modification time is the second key and the file
    name the third, so the result never depends on the order in which the
    filesystem happens to list the directory.
    """
    models_dir = Path(models_dir)
    path = Path(path)
    run = _run_name_of(path)
    config = models_dir / f"{run}_training_config.json"
    config_stamp = config.stat().st_mtime if config.exists() else 0.0
    return (config_stamp, path.stat().st_mtime, path.name)


def list_runs(models_dir: Path = PATHS.models) -> List[str]:
    """The runs that have a usable checkpoint in ``models_dir``.

    A run is a checkpoint plus its configuration: ``<run>_best.keras`` and
    ``<run>_training_config.json``.  The list is sorted by name so that the
    application always offers the same choices in the same order.
    """
    models_dir = Path(models_dir)
    runs = set()
    for pattern in ("*_best.keras", "*_final.keras"):
        for path in models_dir.glob(pattern):
            run = _run_name_of(path)
            if run:
                runs.add(run)
    return sorted(runs)


def find_checkpoint(models_dir: Path = PATHS.models,
                    run_name: str = "") -> Path:
    """Locate the checkpoint to use.

    Preference order:

    1. ``<models_dir>/<run_name>_best.keras`` when ``run_name`` is given,
    2. the most recently finished run's ``*_best.keras``,
    3. the most recently written ``*.keras`` in the folder.

    "Most recently finished" is decided by :func:`run_sort_key`, so the
    result is deterministic and independent of the filesystem order.
    """
    models_dir = Path(models_dir)
    if run_name:
        candidate = models_dir / f"{run_name}_best.keras"
        if candidate.exists():
            return candidate
    best = sorted(models_dir.glob("*_best.keras"),
                  key=lambda p: run_sort_key(models_dir, p))
    if best:
        return best[-1]
    any_model = sorted(models_dir.glob("*.keras"),
                       key=lambda p: run_sort_key(models_dir, p))
    if any_model:
        return any_model[-1]
    raise FileNotFoundError(
        f"No trained checkpoint found in {models_dir}.\n"
        "Train one with:  python src/train.py --epochs 30"
    )


def _resolve_run_preprocess(models_dir: Path, run_name: str) -> Dict[str, object]:
    """Resolve the histogram enhancement of one run.

    The enhancement is a **per-run** property: a model trained on the CLAHE
    dataset expects enhanced frames, the original model expects raw ones.

    ``models/preprocessing_config.json`` is a *single* shared file that every
    training run overwrites, so it cannot be the authority here.  The run's
    own ``models/<run>_training_config.json`` is:

    * if it carries a ``preprocess_config`` block, that block is
      authoritative - and a block **without** an ``enhancement`` key means
      the run predates the feature and was trained on the raw frames, so it
      defaults to ``{"method": "none"}``;
    * otherwise (no training config at all) the shared file is the only
      source available, and it is used as-is.
    """
    models_dir = Path(models_dir)
    config_path = models_dir / f"{run_name}_training_config.json"
    if config_path.exists():
        import json

        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:  # pragma: no cover - a broken file must not stop us
            data = {}
        run_preprocess = data.get("preprocess_config") or {}
        if run_preprocess:
            return {
                "enhancement": dict(run_preprocess.get("enhancement")
                                    or {"method": "none"}),
                "enhancement_preapplied": bool(
                    run_preprocess.get("enhancement_preapplied", False)
                ),
            }
    return {}


def load_bundle(models_dir: Path = PATHS.models,
                run_name: str = "",
                checkpoint: Optional[Path] = None,
                apply_calibration: bool = True) -> ModelBundle:
    """Load the checkpoint together with its configuration.

    ``apply_calibration``
        When true (the default) the label-prior correction of
        ``models/<run>_calibration.json`` is loaded and applied to every
        prediction.  Set it to false to get the **raw network output** — which
        is what the evaluation script measures, because the shipped offset is
        fitted on the expert frames and would make the score in-sample.
    """
    import tensorflow as tf

    models_dir = Path(models_dir)
    checkpoint_path = Path(checkpoint) if checkpoint else find_checkpoint(models_dir, run_name)

    preprocess_path = models_dir / "preprocessing_config.json"
    if not preprocess_path.exists():
        raise FileNotFoundError(
            f"Preprocessing config not found: {preprocess_path}\n"
            "Run:  python src/preprocessing.py  (or train the model first)"
        )
    preprocess_config = PreprocessConfig.load(preprocess_path)

    # The run name is derived from the checkpoint, so the architecture config
    # and the calibration always belong to *this* checkpoint.
    run = run_name or _run_name_of(checkpoint_path)
    training_config_path = models_dir / f"{run}_training_config.json"

    model_config = UNetConfig()
    if training_config_path.exists():
        import json

        data = json.loads(training_config_path.read_text(encoding="utf-8"))
        if data.get("model_config"):
            model_config = UNetConfig.from_dict(data["model_config"])

    # The histogram enhancement is a per-run property - see
    # ``_resolve_run_preprocess`` for why the shared file is not the
    # authority here.
    resolved = _resolve_run_preprocess(models_dir, run)
    if resolved:
        preprocess_config.enhancement = dict(resolved["enhancement"])
        preprocess_config.enhancement_preapplied = bool(
            resolved["enhancement_preapplied"]
        )

    model = None
    try:
        model = tf.keras.models.load_model(checkpoint_path, compile=False)
    except Exception:
        # Fall back to rebuilding the architecture from the config.
        model = build_unet(model_config,
                           input_size=(preprocess_config.image_size[0],
                                       preprocess_config.image_size[1]))
        model.load_weights(checkpoint_path)

    # The checkpoint knows its own input geometry.  If the preprocessing
    # config disagrees with it - which happens when a new training run has
    # not rewritten the config yet - the **checkpoint wins**: resizing to the
    # wrong resolution would make every prediction meaningless (or crash).
    expected = _model_input_size(model)
    if expected is not None and tuple(expected) != tuple(preprocess_config.image_size):
        print(
            f"[inference] WARNING: {checkpoint_path.name} expects "
            f"{expected[0]}x{expected[1]} px but the preprocessing config says "
            f"{preprocess_config.image_size[0]}x{preprocess_config.image_size[1]} px. "
            "Using the checkpoint's resolution.",
            file=sys.stderr,
        )
        preprocess_config.image_size = (int(expected[0]), int(expected[1]))

    class_bias, tta = (_load_calibration(models_dir, run)
                       if apply_calibration else (None, False))

    return ModelBundle(
        model=model,
        preprocess_config=preprocess_config,
        model_config=model_config,
        checkpoint_path=checkpoint_path,
        run_name=run,
        class_bias=class_bias,
        tta=tta,
    )


def _model_input_size(model: object) -> Optional[Tuple[int, int]]:
    """The ``(height, width)`` a Keras model expects, or ``None``.

    The checkpoint is the authority on its own geometry: a preprocessing
    config that disagrees with it is stale, and trusting it would feed the
    network tensors of the wrong size.
    """
    try:
        shape = getattr(model, "input_shape", None)
        if shape is None:
            inputs = getattr(model, "inputs", None)
            if not inputs:
                return None
            shape = inputs[0].shape
        # ``input_shape`` is ``(batch, height, width, channels)``.
        height, width = int(shape[1]), int(shape[2])
    except Exception:  # pragma: no cover - defensive
        return None
    if height <= 0 or width <= 0:
        return None
    return height, width


def _run_name_of(checkpoint_path: Path) -> str:
    """The run name a checkpoint belongs to (``unet_x_best.keras`` -> ``unet_x``).

    Deriving it from the checkpoint (rather than from an arbitrary config
    file) guarantees that the calibration of *this* checkpoint is the one
    that gets applied.
    """
    stem = Path(checkpoint_path).stem
    for suffix in ("_best", "_final"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _load_calibration(models_dir: Path, run_name: str) -> Tuple[Optional[np.ndarray], bool]:
    """Read the optional label-prior correction of a run.

    ``models/<run>_calibration.json`` is written by ``src/calibrate.py``.  When
    it exists the per-class log-prior offsets are applied to every prediction,
    which is what makes the app and the CLI reproduce the *calibrated* model
    that was evaluated in Phase 5.
    """
    path = Path(models_dir) / f"{run_name}_calibration.json"
    if not path.exists():
        return None, False
    try:
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
        bias = np.asarray(data["class_bias"], dtype=np.float32)
        if bias.shape != (NUM_CLASSES,):
            return None, False
        tta = str(data.get("tta", "none")) != "none"
        return bias, tta
    except Exception:  # pragma: no cover - a broken file must not stop the app
        return None, False


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def enhanced_input(image: np.ndarray,
                   config: PreprocessConfig,
                   already_enhanced: bool = False) -> np.ndarray:
    """The image the network actually sees, at the native resolution.

    This is the **enhancement stage only**: the raw frame is turned into the
    histogram-enhanced frame that the checkpoint was trained on, and nothing
    else.  The resize and the normalisation happen afterwards in
    :func:`preprocess_image_array`.

    ``already_enhanced``
        Set it when the frame in hand is already the enhanced one - for
        example a PNG read from ``clahe_dataset/``.  Enhancing such a frame a
        second time would change it again (the histogram would be stretched
        twice) and the prediction would no longer match the training
        distribution.  The flag makes that mistake impossible to make by
        accident.
    """
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.shape[2] > 3:
        image = image[..., :3]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    if already_enhanced:
        return image
    return apply_enhancement(image, config)


def preprocess_image_array(image: np.ndarray,
                           config: PreprocessConfig,
                           already_enhanced: bool = False) -> np.ndarray:
    """Resize + normalise a single RGB image into a model input tensor.

    No augmentation is applied - at inference time the image must be treated
    exactly as NASA recorded it.

    The **histogram enhancement** is applied first, at the native resolution,
    because it is a local operator (the CLAHE tiles are defined in pixels of
    the frame they are applied to).  A model trained on the CLAHE dataset
    therefore receives exactly the same kind of image it was trained on,
    even though the user uploaded a raw frame.

    ``already_enhanced`` skips that first stage - see :func:`enhanced_input`.
    """
    image = enhanced_input(image, config, already_enhanced=already_enhanced)
    resized = resize_image(image, config.image_size)
    return normalize_image(resized, config).astype(np.float32)


def model_probabilities(bundle: ModelBundle, tensors: np.ndarray,
                        batch_size: int = 8) -> np.ndarray:
    """Class probabilities for a stack of preprocessed tensors.

    With ``bundle.tta`` the prediction is averaged over the identity and the
    **horizontal flip**.  The horizontal flip is the one geometric
    augmentation that is part of the training distribution
    (``AugmentationConfig.horizontal_flip = 0.5``), so the flipped
    prediction is in-distribution; a vertical flip is deliberately not used,
    because the network has never seen an upside-down Mars panorama.
    """
    tensors = np.asarray(tensors, dtype=np.float32)
    outputs: List[np.ndarray] = []
    for start in range(0, len(tensors), batch_size):
        block = tensors[start:start + batch_size]
        probs = bundle.model.predict(block, verbose=0)
        if bundle.tta:
            flipped = bundle.model.predict(block[:, :, ::-1, :], verbose=0)
            probs = probs + flipped[:, :, ::-1, :]
            probs = probs / 2.0
        outputs.append(np.asarray(probs, dtype=np.float32))
    return np.concatenate(outputs, axis=0)


def masks_from_probabilities(probabilities: np.ndarray,
                             class_bias: Optional[np.ndarray] = None) -> np.ndarray:
    """Turn class probabilities into class-id masks.

    ``class_bias`` is the optional per-class log-prior offset of the label
    correction; it is added to the log-probabilities before the argmax, which
    is exactly the rule the calibration was fitted with.
    """
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if class_bias is not None and np.any(class_bias != 0.0):
        scores = np.log(np.clip(probabilities, 1e-8, 1.0)) + class_bias.astype(np.float32)
    else:
        scores = probabilities
    return np.argmax(scores, axis=-1).astype(np.uint8)


def predict_array(bundle: ModelBundle, image: np.ndarray,
                  already_enhanced: bool = False) -> np.ndarray:
    """Predict a terrain mask for one image.

    Returns a ``uint8`` mask with the original image resolution, containing
    the class ids ``0..3``.

    ``already_enhanced``
        ``False`` (the default) means *raw frame*: the enhancement that the
        selected run was trained with is applied here.  ``True`` means the
        frame is already enhanced and must not be enhanced again.
    """
    original_h, original_w = np.asarray(image).shape[:2]
    tensor = preprocess_image_array(image, bundle.preprocess_config,
                                    already_enhanced=already_enhanced)
    batch = np.expand_dims(tensor, axis=0)
    probabilities = model_probabilities(bundle, batch)
    mask = masks_from_probabilities(probabilities, bundle.class_bias)[0]
    if mask.shape != (original_h, original_w):
        mask = resize_mask(mask, (original_w, original_h))
    return mask


def predict_batch(bundle: ModelBundle, images: Sequence[np.ndarray],
                  batch_size: int = 8,
                  already_enhanced: bool = False) -> List[np.ndarray]:
    """Predict several images at once (same preprocessing as ``predict_array``)."""
    if not images:
        return []
    tensors = np.stack([preprocess_image_array(img, bundle.preprocess_config,
                                               already_enhanced=already_enhanced)
                        for img in images]).astype(np.float32)
    probabilities = model_probabilities(bundle, tensors, batch_size=batch_size)
    masks = masks_from_probabilities(probabilities, bundle.class_bias)
    return [masks[i] for i in range(len(masks))]


def class_distribution(mask: np.ndarray) -> Dict[int, float]:
    """Percentage of pixels per class in a predicted mask."""
    mask = np.asarray(mask)
    total = mask.size
    if total == 0:
        return {c: 0.0 for c in range(NUM_CLASSES)}
    values, counts = np.unique(mask, return_counts=True)
    lookup = {int(v): int(c) for v, c in zip(values, counts)}
    return {c: 100.0 * lookup.get(c, 0) / total for c in range(NUM_CLASSES)}


def predict_file(bundle: ModelBundle, path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Predict the mask of an image file; returns ``(image, mask)``."""
    image = load_image(Path(path))
    return image, predict_array(bundle, image)


if __name__ == "__main__":  # pragma: no cover
    bundle = load_bundle()
    print(f"checkpoint : {bundle.checkpoint_path}")
    print(f"resolution : {bundle.image_size}")
    print(f"model      : {bundle.model_config.to_dict()}")
