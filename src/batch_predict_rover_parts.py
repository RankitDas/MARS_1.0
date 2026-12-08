"""
batch_predict_rover_parts.py
============================

Predict all images in final dataset/image_enhanced/rover_parts/ using the
trained U-Net checkpoint.  Saves pseudo-label masks (greyscale class-id PNGs)
and coloured masks to outputs/predictions_new_dataset/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import TERRAIN_CLASSES
from inference import load_bundle, predict_array
from preprocessing import load_image
from visualize import mask_to_color

FOLDER = Path("final dataset") / "image_enhanced" / "rover_parts"
OUT_DIR = Path("outputs") / "predictions_new_dataset"


def main() -> int:
    start = time.perf_counter()

    bundle = load_bundle()
    print(f"Checkpoint : {bundle.checkpoint_path}")
    print(f"Resolution : {bundle.image_size[0]}x{bundle.image_size[1]} px")
    print(f"Calibration: {'applied' if getattr(bundle, 'is_calibrated', False) else 'none'}")
    print()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ``find_images`` de-duplicates by the resolved path: on a case-insensitive
    # file system ``*.JPG`` and ``*.jpg`` match the same files.
    from batch_predict_new_dataset import find_images

    jpgs = find_images(FOLDER)
    print(f"Found {len(jpgs)} rover_parts images")

    ok = 0
    fail = 0

    for i, jpg in enumerate(jpgs):
        stem = jpg.stem
        classes_path = OUT_DIR / f"{stem}_classes.png"
        color_path = OUT_DIR / f"{stem}_coloured.png"

        # Skip if already done
        if classes_path.exists() and color_path.exists():
            continue

        try:
            image = load_image(jpg)
            mask = predict_array(bundle, image)

            import cv2

            cv2.imwrite(str(classes_path), mask)
            cv2.imwrite(str(color_path), cv2.cvtColor(mask_to_color(mask), cv2.COLOR_RGB2BGR))

            ok += 1
        except Exception as exc:  # pragma: no cover - defensive
            fail += 1
            print(f"  FAIL {jpg.name}: {exc}")

        if (i + 1) % 50 == 0:
            elapsed = time.perf_counter() - start
            print(f"  Progress: {i + 1}/{len(jpgs)} done ({ok} ok, {fail} fail) - {elapsed:.1f}s")

    elapsed = time.perf_counter() - start
    print(f"\nDone! OK: {ok}, FAIL: {fail}, Time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Throughput: {ok/elapsed:.1f} images/s")
    print(f"Pseudo-label masks saved to: {OUT_DIR}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
