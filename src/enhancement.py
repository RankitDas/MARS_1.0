"""
enhancement.py
==============
Histogram enhancement for the NASA AI4Mars terrain images.

Why this module exists
----------------------
The raw AI4Mars navigation-camera frames are *very* low contrast.  NASA
archives them as 8-bit greyscale-ish panoramas whose useful signal occupies
a narrow band of the intensity range; the sky is blown out, the shadowed
foreground is crushed to black, and the bedrock/sand distinction that the
segmentation task depends on is barely a few intensity levels apart.

A convolutional network sees exactly what the histogram shows: if 70 % of the
pixels sit in 20 intensity levels, the first convolution layer has almost no
input signal to work with.  Two classical remedies are used here, in this
order:

1. **CLAHE** (Contrast Limited Adaptive Histogram Equalisation, Zuiderveld
   1994).  A *local* histogram equalisation: the image is divided into a grid
   of tiles, a histogram is computed per tile, the equalisation is clipped at
   a contrast limit (which stops the noise amplification that plain local
   equalisation causes), and the tile results are bilinearly interpolated.
   This recovers local contrast in the dark foreground *and* in the bright
   horizon without touching the global dynamic range.

2. **Histogram fixing** (global equalisation of the L channel).  CLAHE is a
   local operator, so it deliberately leaves the *global* histogram roughly
   where it was.  The second stage equalises the global histogram of the
   enhanced L channel and blends the result with the CLAHE output
   (``blend`` in :class:`ClaheConfig`).  The blend keeps CLAHE's local
   structure while pulling the global histogram towards uniform.

Everything happens in **CIELAB** space and only the L (lightness) channel is
touched, so the colour information of the frames survives untouched.

The very same functions are used by

* ``src/build_clahe_dataset.py``  - materialises the CLAHE dataset on disk,
* ``src/preprocessing.py``         - the inference path (so that the model
  sees exactly the same kind of image it was trained on),

which is what keeps the training distribution and the serving distribution
identical.

Determinism
-----------
CLAHE and histogram equalisation are deterministic functions of the input
image - there is no random component anywhere in this module.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
@dataclass
class ClaheConfig:
    """How the histogram enhancement is applied.

    Attributes
    ----------
    method:
        ``"none"``   - the image is returned unchanged,
        ``"clahe"``  - CLAHE + global histogram fixing (the default).
    clip_limit:
        The CLAHE contrast limit.  ``2.0`` is the OpenCV default and the
        value used for every measurement in this project.  Lower values
        suppress noise amplification more aggressively.
    tile_grid_size:
        ``(columns, rows)`` of the CLAHE tile grid.  ``(8, 8)`` is the
        OpenCV default; on a 1024x1024 frame every tile is 128x128 px.
    histogram_equalize:
        Whether the global histogram fixing stage runs after CLAHE.
    blend:
        How much of the globally-equalised image is mixed back in:
        ``0.0`` = pure CLAHE, ``1.0`` = pure global equalisation.
        ``0.5`` keeps half of each.
    """

    method: str = "clahe"
    clip_limit: float = 2.0
    tile_grid_size: Tuple[int, int] = (8, 8)
    histogram_equalize: bool = True
    blend: float = 0.5

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["tile_grid_size"] = list(self.tile_grid_size)
        return d

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, object]]) -> "ClaheConfig":
        if not data:
            return cls()
        data = dict(data)
        grid = data.get("tile_grid_size")
        if grid is not None:
            data["tile_grid_size"] = tuple(int(v) for v in grid)  # type: ignore[assignment]
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def validate(self) -> None:
        if self.method not in ("none", "clahe"):
            raise ValueError(f"Unknown enhancement method: {self.method!r}")
        if self.clip_limit <= 0:
            raise ValueError("clip_limit must be positive")
        if self.blend < 0.0 or self.blend > 1.0:
            raise ValueError("blend must be in [0, 1]")
        if len(self.tile_grid_size) != 2 or min(self.tile_grid_size) < 1:
            raise ValueError("tile_grid_size must be a pair of positive integers")


#: The configuration used for every measurement in this project.
DEFAULT_CLAHE_CONFIG = ClaheConfig()


# ---------------------------------------------------------------------------
# 2. The enhancement itself
# ---------------------------------------------------------------------------
def _to_rgb(image: np.ndarray) -> np.ndarray:
    """Normalise any input to an RGB ``uint8`` array."""
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.shape[2] > 3:
        image = image[..., :3]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def apply_clahe(image: np.ndarray,
                config: Optional[ClaheConfig] = None) -> np.ndarray:
    """Enhance the contrast of an RGB image with CLAHE + histogram fixing.

    Parameters
    ----------
    image:
        RGB array, ``uint8``, shape (H, W, 3) or (H, W).
    config:
        The enhancement settings; the project default is used when omitted.

    Returns
    -------
    np.ndarray
        An RGB ``uint8`` array with the same shape as the input.
    """
    config = config or DEFAULT_CLAHE_CONFIG
    config.validate()

    rgb = _to_rgb(image)
    if config.method == "none":
        return rgb.copy()

    clahe = cv2.createCLAHE(
        clipLimit=float(config.clip_limit),
        tileGridSize=(int(config.tile_grid_size[0]), int(config.tile_grid_size[1])),
    )

    # CIELAB: only the L channel carries the contrast information we want to
    # stretch; a and b (the colour) are left alone.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0]

    enhanced = clahe.apply(lightness)

    if config.histogram_equalize:
        equalized = cv2.equalizeHist(enhanced)
        alpha = float(np.clip(config.blend, 0.0, 1.0))
        enhanced = cv2.addWeighted(enhanced, 1.0 - alpha, equalized, alpha, 0.0)

    lab[..., 0] = enhanced
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def apply_enhancement(image: np.ndarray,
                      config: Optional[ClaheConfig] = None) -> np.ndarray:
    """Apply the configured enhancement (currently only CLAHE is defined)."""
    return apply_clahe(image, config)


# ---------------------------------------------------------------------------
# 3. Histogram measurement
# ---------------------------------------------------------------------------
def histogram_stats(image: np.ndarray) -> Dict[str, float]:
    """Measure the intensity distribution of an image.

    The statistics are computed on the **L channel** of CIELAB, because that
    is the channel the enhancement operates on and the one the histogram
    equalisation flattens.

    Returns a dictionary with

    ``mean`` / ``std``
        The first two moments of the lightness channel.
    ``entropy``
        Shannon entropy of the 256-bin histogram, in bits (8.0 = a perfectly
        uniform histogram).
    ``uniformity``
        ``entropy / 8`` - the fraction of the maximum possible entropy.
    ``chi_square_to_uniform``
        The chi-square distance between the observed histogram and the
        uniform one.  ``0`` = perfectly flat histogram.  This is the number
        that quantifies "the histogram was fixed".
    ``clipped_low`` / ``clipped_high``
        The percentage of pixels at 0 and at 255 (the two ways a histogram can
        be "broken" - crushed shadows and blown highlights).
    ``dynamic_range``
        The 0.5th..99.5th percentile span, which is robust against a few
        extreme pixels.
    """
    rgb = _to_rgb(image)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0]

    values = lightness.reshape(-1)
    hist = np.bincount(values, minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return {
            "mean": 0.0, "std": 0.0, "entropy": 0.0, "uniformity": 0.0,
            "chi_square_to_uniform": 0.0, "clipped_low": 0.0,
            "clipped_high": 0.0, "dynamic_range": 0.0,
        }

    probabilities = hist / total
    nonzero = probabilities[probabilities > 0]
    entropy = float(-np.sum(nonzero * np.log2(nonzero)))

    expected = total / 256.0
    chi_square = float(np.sum((hist - expected) ** 2) / expected)

    percentiles = np.percentile(values, [0.5, 99.5])
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "entropy": entropy,
        "uniformity": entropy / 8.0,
        "chi_square_to_uniform": chi_square,
        "clipped_low": float(100.0 * hist[0] / total),
        "clipped_high": float(100.0 * hist[255] / total),
        "dynamic_range": float(percentiles[1] - percentiles[0]),
    }


def histogram_curve(image: np.ndarray, bins: int = 256) -> List[int]:
    """The 256-bin intensity histogram of the lightness channel."""
    rgb = _to_rgb(image)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hist = np.bincount(lab[..., 0].reshape(-1), minlength=256)
    return [int(v) for v in hist[:bins]]


def compare_histograms(original: np.ndarray,
                       enhanced: np.ndarray) -> Dict[str, object]:
    """Before/after histogram statistics plus the mean absolute L difference."""
    before = histogram_stats(original)
    after = histogram_stats(enhanced)

    lab_before = cv2.cvtColor(_to_rgb(original), cv2.COLOR_RGB2LAB)[..., 0]
    lab_after = cv2.cvtColor(_to_rgb(enhanced), cv2.COLOR_RGB2LAB)[..., 0]
    difference = np.abs(lab_after.astype(np.int16) - lab_before.astype(np.int16))

    return {
        "before": before,
        "after": after,
        "mean_abs_luma_change": float(difference.mean()),
        "median_abs_luma_change": float(np.median(difference)),
        "max_abs_luma_change": int(difference.max()),
        "entropy_gain_bits": after["entropy"] - before["entropy"],
        "uniformity_gain": after["uniformity"] - before["uniformity"],
        "chi_square_reduction": before["chi_square_to_uniform"] - after["chi_square_to_uniform"],
    }


# ---------------------------------------------------------------------------
# 4. CLI - measure the enhancement on a folder of images
# ---------------------------------------------------------------------------
def measure_folder(folder: Path,
                   config: Optional[ClaheConfig] = None,
                   limit: int = 0,
                   extensions: Sequence[str] = (".jpg", ".jpeg", ".png", ".bmp", ".tif")) -> Dict[str, object]:
    """Measure the histogram before/after the enhancement over a folder."""
    config = config or DEFAULT_CLAHE_CONFIG
    from preprocessing import load_image

    paths: List[Path] = []
    for ext in extensions:
        paths.extend(sorted(Path(folder).rglob(f"*{ext}")))
    if limit:
        paths = paths[:limit]

    rows: List[Dict[str, float]] = []
    for path in paths:
        try:
            image = load_image(path)
        except Exception:  # pragma: no cover - corrupt file guard
            continue
        enhanced = apply_clahe(image, config)
        comparison = compare_histograms(image, enhanced)
        row = {"before": comparison["before"], "after": comparison["after"]}
        row.update({k: v for k, v in comparison.items()
                    if not isinstance(v, dict)})
        rows.append(row)

    if not rows:
        return {"n_images": 0, "config": config.to_dict()}

    def _avg(key: str, section: str) -> float:
        return float(np.mean([r[section][key] for r in rows]))

    return {
        "n_images": len(rows),
        "config": config.to_dict(),
        "before": {key: _avg(key, "before") for key in rows[0]["before"]},
        "after": {key: _avg(key, "after") for key in rows[0]["after"]},
        "mean_abs_luma_change": float(np.mean([r["mean_abs_luma_change"] for r in rows])),
        "entropy_gain_bits": float(np.mean([r["entropy_gain_bits"] for r in rows])),
        "uniformity_gain": float(np.mean([r["uniformity_gain"] for r in rows])),
        "chi_square_reduction": float(np.mean([r["chi_square_reduction"] for r in rows])),
    }


if __name__ == "__main__":  # pragma: no cover - manual helper
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Measure the CLAHE enhancement.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--clip-limit", type=float, default=2.0)
    parser.add_argument("--tile-grid", type=int, nargs=2, default=[8, 8])
    parser.add_argument("--no-histogram-equalize", dest="hist_equalize",
                        action="store_false", default=True)
    args = parser.parse_args()

    cfg = ClaheConfig(
        clip_limit=args.clip_limit,
        tile_grid_size=(args.tile_grid[0], args.tile_grid[1]),
        histogram_equalize=args.hist_equalize,
    )
    result = measure_folder(args.folder, cfg, limit=args.limit)
    print(json.dumps(result, indent=2))
