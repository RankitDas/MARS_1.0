"""
preprocessing.py
================
Phase 2 - the complete preprocessing pipeline for NASA AI4Mars.

Everything in this module is **framework agnostic** (NumPy + OpenCV only).
That is deliberate: the exact same code is used by

* the exploration/preview notebook,
* the TensorFlow training pipeline (``src/data_loader.py``),
* the evaluation script, and
* the Streamlit application.

so there is only ever *one* implementation of "how do we turn a NASA file
into a training tensor".  A single source of truth is the surest way to avoid
the classic bug where the app renders masks differently from the trainer.

Pipeline overview
-----------------
::

    raw .JPG + raw .png label
        │
        ├─ load              (RGB uint8 image, 2-D class-id mask)
        ├─ apply aux masks   (rover hardware / >30 m region -> IGNORE)
        ├─ paired crop       (image and mask cropped identically)
        ├─ resize            (image: INTER_AREA, mask: INTER_NEAREST)
        ├─ rotate / shift    (mask filled with IGNORE where new pixels appear)
        ├─ flip              (horizontal / vertical)
        ├─ photometric       (brightness + contrast, image only)
        ├─ normalize         (scale to [0,1] or standardise)
        └─ encode mask       (class ids 0..3, 255 = ignore)

Two rules are absolute and are enforced by the unit tests:

1. **Masks are never resized with a smoothing interpolation.**
   ``INTER_LINEAR`` on a class-id mask invents class 1.5 and destroys the
   labels.  Only ``INTER_NEAREST`` is allowed.
2. **Geometric augmentation is applied *identically* to image and mask.**
   Any pixel of the mask that ends up without a matching image pixel becomes
   ``255`` (IGNORE) rather than being silently mislabelled.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import (  # noqa: E402
    IGNORE_INDEX,
    NUM_CLASSES,
    PATHS,
    VALID_LABEL_VALUES,
)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
#: Working resolution.  The native NASA images are 1024x1024; 256x256 keeps
#: 4 terrain classes separable while fitting a U-Net on a single consumer GPU.
#: Override with ``--image-size`` or ``PreprocessConfig(image_size=...)``.
DEFAULT_IMAGE_SIZE: Tuple[int, int] = (256, 256)

#: Interpolation used for the *image*.  INTER_AREA is the correct choice when
#: downscaling because it averages over the source pixels instead of
#: point-sampling them (which would alias away small rocks).
IMAGE_INTERPOLATION = cv2.INTER_AREA

#: Interpolation used for the *mask*.  NEVER change this.
MASK_INTERPOLATION = cv2.INTER_NEAREST

#: Border value used when geometry introduces new pixels in the mask.
MASK_BORDER_VALUE = IGNORE_INDEX


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class AugmentationConfig:
    """Probabilities and ranges of the data augmentation pipeline.

    Defaults are chosen for **rover navigation cameras**, not for satellite
    imagery:

    * ``horizontal_flip=0.5`` - rover cameras look forward and sideways, so a
      mirrored scene is a physically plausible view.
    * ``vertical_flip=0.0`` - MSL/MER navigation cameras are rigidly mounted
      with a fixed horizon.  Flipping vertically puts the sky at the bottom
      and teaches the network something that never happens on Mars.  It is
      available (``> 0``) for experiments and for orbital (HiRISE-like) data.
    * ``rotation_range=20.0`` - the rover's tilt changes slowly; a 20 degree
      band is generous but plausible.  Larger angles break the "horizon at the
      top" prior.
    * ``brightness/contrast`` - rover images are auto-exposed, so their
      brightness varies a lot between sols and terrains; a wide range is
      appropriate.
    """

    horizontal_flip: float = 0.5
    vertical_flip: float = 0.0
    rotation_range: float = 20.0
    translate_range: float = 0.05          # fraction of width/height
    crop_scale_range: Tuple[float, float] = (0.70, 1.0)
    brightness_range: Tuple[float, float] = (0.8, 1.2)
    contrast_range: Tuple[float, float] = (0.8, 1.2)
    enabled: bool = True

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["crop_scale_range"] = list(self.crop_scale_range)
        d["brightness_range"] = list(self.brightness_range)
        d["contrast_range"] = list(self.contrast_range)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "AugmentationConfig":
        data = dict(data)
        for key in ("crop_scale_range", "brightness_range", "contrast_range"):
            if key in data and data[key] is not None:
                data[key] = tuple(data[key])  # type: ignore[assignment]
        return cls(**data)  # type: ignore[arg-type]


@dataclass
class PreprocessConfig:
    """Everything that defines how a raw NASA file becomes a training tensor."""

    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE
    normalization: str = "unit"           # 'unit' (÷255) | 'standardize'
    channel_mean: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    channel_std: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    apply_auxiliary_masks: bool = True    # rover + 30 m range -> IGNORE
    drop_empty_masks: bool = True         # skip samples with no labelled pixel
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    seed: int = 42
    #: The histogram enhancement that defines the **serving** input
    #: distribution.  ``{"method": "none"}`` (the default) means "the raw
    #: NASA frame is what the network expects".  ``{"method": "clahe", ...}``
    #: means the network was trained on CLAHE-enhanced frames, so an image
    #: that arrives at inference time must be enhanced the same way before
    #: it is fed to the network.
    #:
    #: The setting is *not* a free-form flag: the training script derives it
    #: from the dataset it is given (the CLAHE dataset carries its own
    #: ``clahe_report.json``), so the training distribution and the serving
    #: distribution can never drift apart.
    enhancement: Dict[str, object] = field(default_factory=lambda: {"method": "none"})
    #: True when the images **on disk** already carry the enhancement.  The
    #: CLAHE dataset stores the enhanced frames, so the loader must not
    #: enhance them a second time - but an image uploaded to the app is raw
    #: and therefore *must* be enhanced at inference time.
    enhancement_preapplied: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "image_size": list(self.image_size),
            "normalization": self.normalization,
            "channel_mean": list(self.channel_mean),
            "channel_std": list(self.channel_std),
            "apply_auxiliary_masks": self.apply_auxiliary_masks,
            "drop_empty_masks": self.drop_empty_masks,
            "augmentation": self.augmentation.to_dict(),
            "seed": self.seed,
            "enhancement": dict(self.enhancement),
            "enhancement_preapplied": self.enhancement_preapplied,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "PreprocessConfig":
        data = dict(data)
        data["image_size"] = tuple(data.get("image_size", DEFAULT_IMAGE_SIZE))  # type: ignore
        data["channel_mean"] = tuple(data.get("channel_mean", (0, 0, 0)))  # type: ignore
        data["channel_std"] = tuple(data.get("channel_std", (1, 1, 1)))  # type: ignore
        aug = data.pop("augmentation", {})
        # Tolerate configs written by an older version of the code (and
        # configs that carry keys this version does not know about).
        known = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in data.items() if k in known}
        cfg = cls(**filtered)  # type: ignore[arg-type]
        cfg.augmentation = AugmentationConfig.from_dict(aug)  # type: ignore[arg-type]
        return cfg

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "PreprocessConfig":
        data = dict(data)
        data["image_size"] = tuple(data.get("image_size", DEFAULT_IMAGE_SIZE))  # type: ignore
        data["channel_mean"] = tuple(data.get("channel_mean", (0, 0, 0)))  # type: ignore
        data["channel_std"] = tuple(data.get("channel_std", (1, 1, 1)))  # type: ignore
        aug = data.pop("augmentation", {})
        cfg = cls(**data)  # type: ignore[arg-type]
        cfg.augmentation = AugmentationConfig.from_dict(aug)  # type: ignore[arg-type]
        return cfg

    # -- persistence --------------------------------------------------------
    def save(self, path: Path) -> Path:
        """Save the config so the app/evaluator use *exactly* the same setup."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "PreprocessConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_image(path: Path) -> np.ndarray:
    """Read an image as an RGB ``uint8`` array of shape (H, W, 3).

    ``cv2.imread`` returns BGR, so the channels are swapped back here.  If
    OpenCV cannot handle the path (rare Unicode issue on Windows) the loader
    falls back to Pillow.
    """
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        from PIL import Image

        return np.array(Image.open(path).convert("RGB"))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_mask(path: Path) -> np.ndarray:
    """Read a label mask as a 2-D array of **raw class ids** (uint8).

    The AI4Mars masks are greyscale; some tools store them as a 3-channel PNG
    with identical channels, so only the first channel is kept.
    """
    path = Path(path)
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        from PIL import Image

        raw = np.array(Image.open(path))
    if raw.ndim == 3:
        raw = raw[..., 0]
    if raw.dtype != np.uint8:
        raw = raw.astype(np.uint8)
    return raw


def load_binary_mask(path: Path) -> Optional[np.ndarray]:
    """Read a rover / range mask as a 2-D binary array (1 = masked out)."""
    path = Path(path)
    if not Path(path).exists():
        return None
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        from PIL import Image

        raw = np.array(Image.open(path))
    if raw.ndim == 3:
        raw = raw[..., 0]
    return (raw > 0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Mask encoding / validity
# ---------------------------------------------------------------------------
def encode_mask(mask: np.ndarray) -> np.ndarray:
    """Turn a raw label mask into a clean class-id mask.

    * Valid class ids ``0..3`` are kept.
    * ``255`` (NULL / no label) is kept as the ignore index.
    * **Any other value is mapped to 255** so that a corrupt annotation can
      never silently poison the training signal.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"Mask must be 2-D, got shape {mask.shape}")
    out = np.full(mask.shape, IGNORE_INDEX, dtype=np.uint8)
    for value in VALID_LABEL_VALUES:
        out[mask == value] = np.uint8(value)
    return out


def mask_is_empty(mask: np.ndarray) -> bool:
    """True when the mask contains no annotated (non-ignore) pixel."""
    return not bool(np.any((mask != IGNORE_INDEX) & (mask != 255)))


def mask_class_counts(mask: np.ndarray) -> Dict[int, int]:
    """Number of pixels of each class id inside a mask."""
    values, counts = np.unique(mask, return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts)}


def apply_auxiliary_masks(
    mask: np.ndarray,
    rover_mask: Optional[np.ndarray] = None,
    range_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Erase the rover itself and everything beyond 30 m from the label.

    Why this matters
    ----------------
    * The rover hardware is visible in the image but is **not terrain**.  If it
      stays labelled, the network learns the rover's silhouette instead of
      the ground.
    * Terrain beyond 30 m occupies a handful of pixels but is visually
      ambiguous; NASA masks it out for the same reason.

    NASA already applies both masks to the MSL NavCam labels, so for that
    subset the operation is idempotent.  For MER the labels are merged but
    *unmasked* (changelog v0.3), so the operation actually changes something.

    The auxiliary masks are resized with ``INTER_NEAREST`` (they are binary)
    and are only applied where they actually exist.
    """
    out = mask.copy()
    h, w = out.shape[:2]
    for aux in (rover_mask, range_mask):
        if aux is None:
            continue
        aux = np.asarray(aux)
        if aux.shape[:2] != (h, w):
            aux = cv2.resize(aux, (w, h), interpolation=MASK_INTERPOLATION)
        out[(aux > 0)] = IGNORE_INDEX
    return out


# ---------------------------------------------------------------------------
# 3. Geometry
# ---------------------------------------------------------------------------
def resize_image(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize an RGB image to ``size = (width, height)``."""
    w, h = size
    if image.shape[1] == w and image.shape[0] == h:
        return image
    return cv2.resize(image, (w, h), interpolation=IMAGE_INTERPOLATION)


def resize_mask(mask: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize a class-id mask to ``size = (width, height)``.

    ``INTER_NEAREST`` is mandatory: any smoothing would invent class values
    that do not exist on Mars.
    """
    w, h = size
    if mask.shape[1] == w and mask.shape[0] == h:
        return mask
    return cv2.resize(mask, (w, h), interpolation=MASK_INTERPOLATION)


def paired_random_crop(
    image: np.ndarray,
    mask: np.ndarray,
    scale_range: Tuple[float, float],
    rng: np.random.Generator,
    return_box: bool = False,
):
    """Crop a random sub-window **identically** from image and mask.

    A scale of ``1.0`` means "keep the whole frame"; smaller values zoom in.
    The crop is applied to both arrays with the same coordinates, so the
    labels stay aligned with the pixels they describe.

    Parameters
    ----------
    return_box:
        When ``True`` the function also returns ``(top, left)`` so that the
        crop can be verified (used by the unit tests).
    """
    h, w = image.shape[:2]
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    # Keep the aspect ratio of the frame; crop the largest centred square-ish
    # window that fits the requested scale.
    crop_h = max(1, int(round(h * scale)))
    crop_w = max(1, int(round(w * scale)))
    top = int(rng.integers(0, h - crop_h + 1))
    left = int(rng.integers(0, w - crop_w + 1))
    out_img = image[top:top + crop_h, left:left + crop_w]
    out_mask = mask[top:top + crop_h, left:left + crop_w]
    if return_box:
        return out_img, out_mask, (top, left)
    return out_img, out_mask


def paired_rotate(
    image: np.ndarray,
    mask: np.ndarray,
    angle: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate image and mask about their common centre by ``angle`` degrees.

    The image is padded with a reflected border (no black wedges); the mask
    is padded with ``255`` because those pixels have no valid label.
    """
    if abs(angle) < 1e-6:
        return image, mask
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rot_image = cv2.warpAffine(
        image, matrix, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    rot_mask = cv2.warpAffine(
        mask, matrix, (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=MASK_BORDER_VALUE,
    )
    return rot_image, rot_mask


def paired_translate(
    image: np.ndarray,
    mask: np.ndarray,
    dx: int,
    dy: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Shift image and mask by ``(dx, dy)`` pixels.

    Again the image is reflected and the mask is filled with ``255``.
    """
    if dx == 0 and dy == 0:
        return image, mask
    h, w = image.shape[:2]
    matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    out_image = cv2.warpAffine(
        image, matrix, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    out_mask = cv2.warpAffine(
        mask, matrix, (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=MASK_BORDER_VALUE,
    )
    return out_image, out_mask


def paired_flip(
    image: np.ndarray,
    mask: np.ndarray,
    horizontal: bool = False,
    vertical: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flip image and mask together (horizontal and/or vertical)."""
    if horizontal:
        image = np.ascontiguousarray(image[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])
    if vertical:
        image = np.ascontiguousarray(image[::-1, :])
        mask = np.ascontiguousarray(mask[::-1, :])
    return image, mask


def photometric_adjust(
    image: np.ndarray,
    brightness: float,
    contrast: float,
) -> np.ndarray:
    """Apply a brightness factor and a contrast factor to an image.

    ``brightness`` multiplies every pixel; ``contrast`` scales the deviation
    from the image's own mean, so the overall illumination is preserved.
    Only the **image** is touched - the mask must not change.
    """
    img = image.astype(np.float32)
    img = img * float(brightness)
    mean = img.mean()
    img = (img - mean) * float(contrast) + mean
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 4. The augmenter
# ---------------------------------------------------------------------------
class PairedAugmenter:
    """Applies the same geometric transform to an image and its mask.

    The augmenter owns a NumPy random generator so that a given ``seed``
    produces a reproducible sequence of augmentations.  This is what makes
    "run the training twice with the same seed and get the same model"
    possible.

    Order of operations (chosen so the labels stay meaningful)::

        crop (zoom)  ->  rotate  ->  translate  ->  flip  ->  brightness/contrast
    """

    def __init__(self, config: Optional[AugmentationConfig] = None,
                 seed: Optional[int] = None) -> None:
        self.config = config or AugmentationConfig()
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed: int) -> None:
        """Restart the random sequence (called at the start of each epoch)."""
        self.rng = np.random.default_rng(seed)

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        if not cfg.enabled:
            return image, mask

        # 1. random zoom-in crop (identical window for both arrays)
        image, mask = paired_random_crop(image, mask, cfg.crop_scale_range, self.rng)

        # 2. random rotation
        if cfg.rotation_range > 0:
            angle = float(self.rng.uniform(-cfg.rotation_range, cfg.rotation_range))
            image, mask = paired_rotate(image, mask, angle)

        # 3. random translation
        if cfg.translate_range > 0:
            h, w = image.shape[:2]
            dx = int(self.rng.uniform(-cfg.translate_range, cfg.translate_range) * w)
            dy = int(self.rng.uniform(-cfg.translate_range, cfg.translate_range) * h)
            image, mask = paired_translate(image, mask, dx, dy)

        # 4. flips
        if self.rng.random() < cfg.horizontal_flip:
            image, mask = paired_flip(image, mask, horizontal=True)
        if self.rng.random() < cfg.vertical_flip:
            image, mask = paired_flip(image, mask, vertical=True)

        # 5. photometric changes (image only)
        brightness = float(self.rng.uniform(*cfg.brightness_range))
        contrast = float(self.rng.uniform(*cfg.contrast_range))
        image = photometric_adjust(image, brightness, contrast)

        return image, mask


# ---------------------------------------------------------------------------
# 5. Histogram enhancement (CLAHE)
# ---------------------------------------------------------------------------
def apply_enhancement(image: np.ndarray,
                      config: PreprocessConfig) -> np.ndarray:
    """Apply the configured histogram enhancement to a raw RGB frame.

    The enhancement is the contract between the *training* distribution and
    the *serving* distribution:

    * a model trained on the **CLAHE dataset** expects a CLAHE-enhanced
      frame.  The enhanced frames are stored on disk, so the training loader
      does not enhance them again (``enhancement_preapplied`` is true) -
      but the app and the CLI receive **raw** uploads and therefore *must*
      enhance them, which is what this function does.

    * a model trained on the **original** dataset has
      ``enhancement = {"method": "none"}`` and this function is a no-op.

    The import is local so that :mod:`src.preprocessing` stays free of a
    hard dependency on :mod:`src.enhancement`.
    """
    method = str(config.enhancement.get("method", "none") or "none")
    if method == "none":
        return image
    from enhancement import ClaheConfig, apply_clahe

    return apply_clahe(image, ClaheConfig.from_dict(config.enhancement))


# ---------------------------------------------------------------------------
# 6. Normalisation
# ---------------------------------------------------------------------------
def normalize_image(image: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Scale an image to float32 in a numerically friendly range.

    ``normalization='unit'``
        ``pixel / 255`` -> ``[0, 1]``.  Simple, stable, and the usual choice
        for CNNs that start with BatchNorm.

    ``normalization='standardize'``
        ``(pixel / 255 - mean) / std`` using the channel statistics of the
        *training* split.  Use this if the model has no normalisation layer
        of its own.

    Returns ``float32`` of shape (H, W, 3).
    """
    img = image.astype(np.float32) / 255.0
    if config.normalization == "standardize":
        mean = np.asarray(config.channel_mean, dtype=np.float32)
        std = np.asarray(config.channel_std, dtype=np.float32)
        std = np.where(std < 1e-6, 1.0, std)
        img = (img - mean) / std
    return img.astype(np.float32)


# ---------------------------------------------------------------------------
# 6. The full pipeline
# ---------------------------------------------------------------------------
@dataclass
class PreprocessedSample:
    """One preprocessed training example."""

    image: np.ndarray        # float32 (H, W, 3)
    mask: np.ndarray         # uint8   (H, W) class ids, 255 = ignore
    sample_id: str = ""
    augmentation_applied: bool = False


def prepare_arrays(
    image: np.ndarray,
    mask: np.ndarray,
    config: PreprocessConfig,
    augmenter: Optional[PairedAugmenter] = None,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Augment and resize an image/mask pair that is already in memory.

    This is the part of :func:`prepare_pair` that works on arrays instead of
    file names.  It exists so that the training loop can keep the *decoded*
    frames in RAM (the expensive part is decoding a 1024x1024 JPEG, not
    training the network) and still apply exactly the same augmentation.

    Returns the **uint8** image and mask at the working resolution plus a
    flag saying whether augmentation was applied.
    """
    image = np.asarray(image)
    mask = np.asarray(mask)

    applied = False
    if augmenter is not None and augmenter.config.enabled:
        image, mask = augmenter(image, mask)
        applied = True

    image = resize_image(image, config.image_size)
    mask = resize_mask(mask, config.image_size)
    mask = encode_mask(mask)
    return image, mask, applied


def prepare_pair(
    image_path: Path,
    mask_path: Path,
    config: PreprocessConfig,
    augmenter: Optional[PairedAugmenter] = None,
    rover_mask_path: Optional[Path] = None,
    range_mask_path: Optional[Path] = None,
    sample_id: str = "",
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Load, clean, augment and resize one image/mask pair.

    Returns the **uint8** image and mask at the working resolution plus a
    flag saying whether augmentation was applied.

    This is the "everything except the final normalisation" half of the
    pipeline.  It is exposed separately because the preview figures and the
    Streamlit app need the displayable ``uint8`` image, whereas the trainer
    needs the normalised ``float32`` one.
    """
    image = load_image(image_path)
    mask = load_mask(mask_path)
    mask = encode_mask(mask)

    # Auxiliary masks are applied at the native resolution - they are aligned
    # with the original frame.
    if config.apply_auxiliary_masks:
        rover = load_binary_mask(rover_mask_path) if rover_mask_path else None
        rng_mask = load_binary_mask(range_mask_path) if range_mask_path else None
        mask = apply_auxiliary_masks(mask, rover, rng_mask)

    # The histogram enhancement is a *local* operator, so it has to run on
    # the native-resolution frame (that is where the CLAHE tiles are
    # defined).  A dataset whose frames are already enhanced on disk is
    # flagged with ``enhancement_preapplied`` and is left alone.
    if not config.enhancement_preapplied:
        image = apply_enhancement(image, config)

    return prepare_arrays(image, mask, config, augmenter)


def preprocess_pair(
    image_path: Path,
    mask_path: Path,
    config: PreprocessConfig,
    augmenter: Optional[PairedAugmenter] = None,
    rover_mask_path: Optional[Path] = None,
    range_mask_path: Optional[Path] = None,
    sample_id: str = "",
) -> PreprocessedSample:
    """Run the complete preprocessing pipeline on one image/mask pair.

    Parameters
    ----------
    image_path, mask_path:
        Paths to the raw NASA files.
    config:
        The :class:`PreprocessConfig` describing resolution, normalisation
        and augmentation.
    augmenter:
        Optional :class:`PairedAugmenter`.  When given, the geometric and
        photometric augmentation is applied **before** the final resize, so
        the crop/rotation operate on the full-resolution data.
    rover_mask_path, range_mask_path:
        Optional auxiliary masks to erase from the label.

    Returns
    -------
    PreprocessedSample
    """
    image, mask, applied = prepare_pair(
        image_path=image_path,
        mask_path=mask_path,
        config=config,
        augmenter=augmenter,
        rover_mask_path=rover_mask_path,
        range_mask_path=range_mask_path,
        sample_id=sample_id,
    )
    return PreprocessedSample(
        image=normalize_image(image, config),
        mask=mask,
        sample_id=sample_id or Path(image_path).stem,
        augmentation_applied=applied,
    )


# ---------------------------------------------------------------------------
# 7. Dataset-level statistics (for the 'standardize' option and the report)
# ---------------------------------------------------------------------------
def compute_channel_statistics(
    image_paths: Sequence[Path],
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """Measure the per-channel mean/std of a set of images.

    The statistics are computed on the **resized but not augmented** images of
    the *training* split only - using the validation/test split would leak
    information into the preprocessing.
    """
    paths = list(image_paths)
    if max_samples is not None and len(paths) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(paths), size=max_samples, replace=False)
        paths = [paths[i] for i in sorted(idx)]

    if not paths:
        return {"n_images": 0, "mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0],
                "note": "no images found"}

    # Welford-style accumulation over pixels for numerical stability.
    total = np.zeros(3, dtype=np.float64)
    total_sq = np.zeros(3, dtype=np.float64)
    count = 0
    for path in paths:
        img = load_image(path).astype(np.float64) / 255.0
        img = resize_image(img.astype(np.float32), image_size).astype(np.float64)
        total += img.sum(axis=(0, 1))
        total_sq += (img ** 2).sum(axis=(0, 1))
        count += img.shape[0] * img.shape[1]

    mean = total / count
    variance = np.maximum(total_sq / count - mean ** 2, 0.0)
    std = np.sqrt(variance)
    std = np.where(std < 1e-6, 1.0, std)
    return {
        "n_images": len(paths),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "note": "computed on the training split only, after resize, before augmentation",
    }


def compute_class_weights(
    mask_paths: Sequence[Path],
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
    working_size: Optional[Tuple[int, int]] = None,
) -> Dict[str, object]:
    """Derive per-class loss weights that counteract the observed imbalance.

    Phase 1 measured a **242x** pixel imbalance (soil 67.8 %, big rock 0.28 %).
    Plain cross-entropy therefore minimises its loss by predicting "soil"
    everywhere.  The standard remedy is to weight each class by the inverse
    of its frequency::

        w_c  proportional to  1 / n_c

    normalised so that the *mean* weight over the classes is 1.0 (which keeps
    the overall loss scale unchanged and therefore keeps the learning rate
    meaningful).

    ``working_size``
        When given, the class distribution is **also** measured on the masks
        downscaled to that resolution — the resolution the network actually
        sees.  This answers two questions that the source-resolution numbers
        cannot: does the class balance survive the downscale, and how many
        frames lose their rarest class completely?  A boulder that covers
        less than one output cell simply cannot be represented.

    Returns
    -------
    dict with the raw counts, the weights and the derived statistics.
    """
    counts = np.zeros(num_classes, dtype=np.float64)
    small_counts = np.zeros(num_classes, dtype=np.float64) if working_size else None
    vanished_frames = 0
    n_masks = 0
    for path in mask_paths:
        mask = encode_mask(load_mask(path))
        valid = mask != ignore_index
        if not valid.any():
            continue
        n_masks += 1
        for c in range(num_classes):
            counts[c] += float(np.count_nonzero((mask == c) & valid))
        if small_counts is not None:
            small = resize_mask(mask, working_size)
            for c in range(num_classes):
                small_counts[c] += float(
                    np.count_nonzero((small == c) & (small != ignore_index)))
            # A frame whose rarest class disappears entirely at the working
            # resolution can never teach the network anything about it.
            if (mask == num_classes - 1).any() and not (small == num_classes - 1).any():
                vanished_frames += 1

    total = counts.sum()
    if total <= 0:
        return {"counts": [0] * num_classes, "weights": [1.0] * num_classes,
                "n_masks": 0}

    freq = counts / total
    # 1/freq, then normalise to mean 1
    raw = np.where(freq > 0, 1.0 / np.maximum(freq, 1e-12), 0.0)
    if raw.sum() > 0:
        weights = raw * (num_classes / raw.sum())
    else:  # pragma: no cover
        weights = np.ones(num_classes, dtype=np.float64)

    result: Dict[str, object] = {
        "counts": [int(v) for v in counts],
        "frequencies": [float(v) for v in freq],
        "weights": [float(v) for v in weights],
        "n_masks": n_masks,
        "total_valid_pixels": int(total),
    }

    if small_counts is not None:
        small_total = float(small_counts.sum())
        small_freq = (small_counts / small_total) if small_total > 0 else small_counts
        result["working_resolution"] = {
            "size": [int(working_size[0]), int(working_size[1])],
            "counts": [int(v) for v in small_counts],
            "frequencies": [float(v) for v in small_freq],
            "total_valid_pixels": int(small_total),
            # The largest relative change of any class share, in percentage
            # points: the answer to "does the class balance survive?".
            "max_share_change_pp": float(
                np.max(np.abs(small_freq - freq)) * 100.0),
            # Frames that contain the rarest class at the source resolution
            # but not at the working resolution.
            "frames_losing_the_rarest_class": int(vanished_frames),
        }

    return result


# ---------------------------------------------------------------------------
# 8. Preview helper (used by the notebook and the report figures)
# ---------------------------------------------------------------------------
def preview_grid(
    samples: Sequence[Tuple[np.ndarray, np.ndarray, str]],
    n_cols: int = 4,
    title: str = "",
) -> "matplotlib.figure.Figure":  # type: ignore[name-defined]
    """Build a 3-row preview figure (original / mask / overlay).

    ``samples`` is a sequence of ``(image_uint8, mask_uint8, caption)``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from visualize import mask_to_color, overlay_mask

    if not samples:
        raise ValueError("No samples to plot")

    n = len(samples)
    n_cols = max(1, min(n_cols, n))
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(3 * n_rows, n_cols, figsize=(3.0 * n_cols, 9.0 * n_rows))
    axes = np.atleast_2d(axes)

    for idx, (image, mask, caption) in enumerate(samples):
        block, col = divmod(idx, n_cols)
        r0 = 3 * block
        axes[r0 + 0, col].imshow(image)
        axes[r0 + 0, col].set_title(caption, fontsize=7)
        axes[r0 + 1, col].imshow(mask_to_color(mask))
        axes[r0 + 2, col].imshow(overlay_mask(image, mask, alpha=0.6))
        for r in range(3):
            axes[r0 + r, col].axis("off")
        if col == 0:
            for r, label in enumerate(["Original", "Mask", "Overlay"]):
                axes[r0 + r, 0].set_ylabel(label)
                axes[r0 + r, 0].axis("on")
                axes[r0 + r, 0].set_xticks([])
                axes[r0 + r, 0].set_yticks([])

    for idx in range(n, n_rows * n_cols):
        block, col = divmod(idx, n_cols)
        for r in range(3):
            axes[3 * block + r, col].axis("off")

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


# ---------------------------------------------------------------------------
# 9. CLI - statistics, figures and verification
# ---------------------------------------------------------------------------
def _summarise_counts(counts: Dict[int, int], num_classes: int = NUM_CLASSES) -> str:
    total = sum(counts.get(c, 0) for c in range(num_classes))
    lines = []
    for c in range(num_classes):
        share = 100.0 * counts.get(c, 0) / total if total else 0.0
        lines.append(f"  class {c}: {counts.get(c, 0):>12,} pixels  ({share:6.3f} %)")
    return "\n".join(lines)


def _render_figures(args, config: PreprocessConfig, train_records: Sequence,
                    weights: Dict[str, object]) -> None:
    """Render the three Phase-2 figures (pipeline, augmentations, weights)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from visualize import mask_to_color, overlay_mask

    usable = [r for r in train_records if r.label_path is not None][:6]
    # Prefer frames that actually carry a label - an all-NULL mask makes for a
    # useless illustration.
    annotated = [r for r in train_records
                 if r.label_path is not None
                 and not mask_is_empty(encode_mask(load_mask(r.label_path)))]
    if len(annotated) >= 4:
        usable = annotated[:6]
    if not usable:
        return

    # Figure 07: raw -> resized -> normalised -> augmented
    augmenter = PairedAugmenter(config.augmentation, seed=config.seed)
    fig, axes = plt.subplots(4, len(usable), figsize=(2.8 * len(usable), 11.5))
    if len(usable) == 1:
        axes = axes.reshape(4, 1)
    for j, record in enumerate(usable):
        raw_img = load_image(record.image_path)
        raw_mask = encode_mask(load_mask(record.label_path))
        small_img = resize_image(raw_img, config.image_size)
        small_mask = resize_mask(raw_mask, config.image_size)
        norm_img = normalize_image(small_img, config)
        aug_img, aug_mask, _ = prepare_pair(
            record.image_path, record.label_path, config, augmenter
        )

        axes[0, j].imshow(raw_img)
        axes[0, j].set_title(f"{record.image_path.name[:14]}\nraw 1024x1024", fontsize=7)
        axes[1, j].imshow(small_img)
        axes[1, j].set_title(f"resized {config.image_size[0]}x{config.image_size[1]}", fontsize=7)
        axes[2, j].imshow(np.clip(norm_img, 0, 1), vmin=0.0, vmax=1.0)
        axes[2, j].set_title(f"normalised\n[{norm_img.min():.2f}, {norm_img.max():.2f}]", fontsize=7)
        axes[3, j].imshow(overlay_mask(aug_img, aug_mask, alpha=0.6))
        axes[3, j].set_title("augmented + overlay", fontsize=7)
        for r in range(4):
            axes[r, j].axis("off")
    for r, label in enumerate(["Raw", "Resized", "Normalised", "Augmented"]):
        axes[r, 0].set_ylabel(label)
        axes[r, 0].axis("on")
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])
    fig.suptitle("AI4Mars - preprocessing pipeline (training split)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p = args.figures / "07_preprocessing_pipeline.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    print(f"  -> {p}")

    # Figure 08: several augmentations of one image
    demo = usable[0]
    augmenter = PairedAugmenter(config.augmentation, seed=config.seed)
    variants = []
    for k in range(6):
        aug_img, aug_mask, _ = prepare_pair(
            demo.image_path, demo.label_path, config, augmenter
        )
        variants.append((aug_img, aug_mask, f"variant {k + 1}"))
    fig = preview_grid(variants, n_cols=3,
                       title=f"Augmentation variants - {demo.image_path.name}")
    p = args.figures / "08_augmentation_variants.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    print(f"  -> {p}")

    # Figure 09: class weights
    fig, ax = plt.subplots(figsize=(8, 4.4))
    names = ["soil", "bedrock", "sand", "big rock"]
    bars = ax.bar(names, weights["weights"], color=["#D9A441", "#8C6D46", "#E7C87A", "#C1443A"])
    for bar, w in zip(bars, weights["weights"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{w:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.set_ylabel("loss weight")
    ax.set_title("Inverse-frequency class weights computed from the training split")
    ax.set_ylim(0, max(weights["weights"]) * 1.18)
    fig.tight_layout()
    p = args.figures / "09_class_weights.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"  -> {p}")


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    """Command line entry point for the Phase-2 preprocessing.

    ::

        python src/preprocessing.py --processed dataset/processed --image-size 256
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Phase 2 - preprocess and analyse the AI4Mars dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--processed", type=Path, default=PATHS.processed,
                        help="Folder containing split_manifest.csv.")
    parser.add_argument("--image-size", type=int, nargs=2, default=list(DEFAULT_IMAGE_SIZE),
                        metavar=("W", "H"), help="Working resolution.")
    parser.add_argument("--normalization", choices=["unit", "standardize"],
                        default="unit", help="Image normalisation mode.")
    parser.add_argument("--stats-images", type=int, default=0,
                        help="Number of training images used for the channel statistics "
                             "(0 = all).")
    parser.add_argument("--no-augmentation", action="store_true",
                        help="Disable augmentation for the preview figures.")
    parser.add_argument("--no-figures", action="store_true",
                        help="Skip the figure rendering (statistics and the "
                             "report are still written).")
    parser.add_argument("--out", type=Path, default=PATHS.reports,
                        help="Where to write the JSON report.")
    parser.add_argument("--figures", type=Path, default=PATHS.figures,
                        help="Where to write the figures.")
    parser.add_argument("--config-out", type=Path, default=PATHS.models / "preprocessing_config.json",
                        help="Where to save the preprocessing config (used by the app).")
    args = parser.parse_args(argv)

    PATHS.ensure()
    from data_loader import load_split_records, split_summary

    records = load_split_records(args.processed)
    print("=" * 74)
    print("AI4Mars - Phase 2 preprocessing")
    print("=" * 74)
    for split, info in split_summary(records).items():
        print(f"  {split:<6}: {info['images']:>5,} images in {info['groups']:>4,} groups")

    config = PreprocessConfig(
        image_size=(args.image_size[0], args.image_size[1]),
        normalization=args.normalization,
    )
    if args.no_augmentation:
        config.augmentation.enabled = False

    train_records = records.get("train", [])
    if not train_records:
        print("No training records found - run build_splits.py first.")
        return 1

    # ---- channel statistics ---------------------------------------------
    print("\n[1/4] Measuring channel statistics on the TRAIN split only ...")
    image_paths = [r.image_path for r in train_records if r.label_path is not None]
    stats = compute_channel_statistics(
        image_paths,
        image_size=config.image_size,
        max_samples=args.stats_images or None,
        seed=config.seed,
    )
    print(f"  images used : {stats['n_images']:,}")
    print(f"  mean        : {['%.4f' % v for v in stats['mean']]}")
    print(f"  std         : {['%.4f' % v for v in stats['std']]}")
    if config.normalization == "standardize":
        config.channel_mean = tuple(stats["mean"])  # type: ignore[assignment]
        config.channel_std = tuple(stats["std"])  # type: ignore[assignment]

    # ---- class weights ---------------------------------------------------
    print("\n[2/4] Computing class weights from the TRAIN split ...")
    mask_paths = [r.label_path for r in train_records if r.label_path is not None]
    weights = compute_class_weights(mask_paths, working_size=config.image_size)
    print(_summarise_counts({c: weights["counts"][c] for c in range(NUM_CLASSES)}))
    print("  inverse-frequency weights (mean = 1.0):")
    for c in range(NUM_CLASSES):
        print(f"    class {c}: {weights['weights'][c]:.4f}")

    # ---- figures ---------------------------------------------------------
    if args.no_figures:
        print("\n[3/4] Skipping the figures (--no-figures).")
    else:
        print("\n[3/4] Rendering preprocessing figures ...")
        _render_figures(args, config, train_records, weights)

    # ---- save ------------------------------------------------------------
    print("\n[4/4] Saving configuration and report ...")
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "config": config.to_dict(),
        "split": split_summary(records),
        "channel_statistics": stats,
        "class_weights": weights,
    }
    working = weights.get("working_resolution")
    if working:
        report["working_resolution"] = working
        print(f"  class balance at {config.image_size[0]}x{config.image_size[1]} px : "
              f"largest change {working['max_share_change_pp']:.4f} pp")
        print(f"  frames that lose their big rock entirely : "
              f"{working['frames_losing_the_rarest_class']}")
    report_path = args.out / "preprocessing_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    config.save(args.config_out)
    print(f"  report : {report_path}")
    print(f"  config : {args.config_out}")

    print("\n" + "=" * 74)
    print("Preprocessing configuration that every later phase will use")
    print("=" * 74)
    print(json.dumps(config.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())

