"""
visualize.py
============
Reusable helpers for turning AI4Mars label masks into human-readable pictures.

These functions are shared by the exploration notebook, the evaluation script
and the Streamlit application, so the colour of "sand" is always the same
everywhere in the project.

Colour convention
-----------------
The *stored* label values (0, 1, 2, 3, 255) are greyscale and are NOT
colours.  For display we map every class id to a distinct, science-inspired
colour:

======  ==========  ========
 id     class       colour
======  ==========  ========
  0     soil        #D9A441
  1     bedrock     #8C6D46
  2     sand        #E7C87A
  3     big rock    #C1443A
255     NULL        #2B2B2B (dark grey)
======  ==========  ========
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import (  # noqa: E402
    CLASS_ID_TO_HEX,
    CLASS_ID_TO_NAME,
    IGNORE_INDEX,
    NUM_CLASSES,
    hex_to_rgb,
)

#: RGB lookup table indexed by class id (0..3); index 255 is handled separately.
CLASS_PALETTE: Dict[int, Tuple[int, int, int]] = {
    cid: hex_to_rgb(hex_color) for cid, hex_color in CLASS_ID_TO_HEX.items()
}
NULL_COLOR: Tuple[int, int, int] = (43, 43, 43)  # #2B2B2B

#: Palette restricted to the 4 real classes (index == class id).
PALETTE_ARRAY = np.array(
    [CLASS_PALETTE[i] for i in range(NUM_CLASSES)], dtype=np.uint8
)


def mask_to_color(mask: np.ndarray) -> np.ndarray:
    """Convert a class-id mask into an RGB visualisation.

    Parameters
    ----------
    mask:
        2-D array of class ids (0..3 and 255 for NULL).

    Returns
    -------
    HxWx3 uint8 RGB image.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2-D mask, got shape {mask.shape}")

    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    out[:] = NULL_COLOR
    for class_id, rgb in CLASS_PALETTE.items():
        out[mask == class_id] = rgb
    return out


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend a colourised mask on top of the original image.

    NULL (255) pixels are left untouched so that unlabelled regions do not
    get a misleading colour.
    """
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    image = image[..., :3].astype(np.float32)

    color = mask_to_color(mask).astype(np.float32)
    valid = (mask != IGNORE_INDEX)[..., None]
    blended = image * (1.0 - alpha) + color * alpha
    out = np.where(valid, blended, image)
    return np.clip(out, 0, 255).astype(np.uint8)


def class_legend_text() -> str:
    """Legend text used by the Streamlit app and the report."""
    lines = []
    for cid in sorted(CLASS_ID_TO_NAME):
        lines.append(f"  {CLASS_ID_TO_HEX[cid]}  {cid} = {CLASS_ID_TO_NAME[cid]}")
    lines.append(f"  {NULL_COLOR[0]:02X}{NULL_COLOR[1]:02X}{NULL_COLOR[2]:02X}  "
                 f"{IGNORE_INDEX} = NULL / no label")
    return "\n".join(lines)


def mask_value_histogram(mask: np.ndarray) -> Dict[int, int]:
    """Count how often each raw label value occurs in a mask."""
    values, counts = np.unique(np.asarray(mask), return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts)}


def label_to_class_ids(mask: np.ndarray) -> np.ndarray:
    """Convert a raw label mask to the integer class-id mask used for training.

    This is an explicit, auditable version of the mapping that is normally
    done with a 256-entry lookup table.  Values that are not part of the
    official encoding are mapped to ``IGNORE_INDEX`` so that a corrupt mask
    cannot silently poison the training signal.
    """
    from dataset_config import VALID_LABEL_VALUES

    mask = np.asarray(mask)
    out = np.full(mask.shape, IGNORE_INDEX, dtype=np.uint8)
    for value in VALID_LABEL_VALUES:
        out[mask == value] = value
    return out


if __name__ == "__main__":  # pragma: no cover
    print("AI4Mars class palette")
    print("-" * 40)
    print(class_legend_text())
