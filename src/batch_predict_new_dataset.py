"""
batch_predict_new_dataset.py
============================

Batch-predict all images in the new 'final dataset/image_enhanced/*' folders
using the trained U-Net checkpoint.  Since these images have NO per-pixel
label masks, the predicted masks are saved as *pseudo-labels* (greyscale
PNGs with class ids 0=soil, 1=bedrock, 2=sand, 3=big rock) and a
category-wise summary report is written to outputs/reports/.

Usage
-----
    python src/batch_predict_new_dataset.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import CLASS_ID_TO_NAME, IGNORE_INDEX, NUM_CLASSES, PATHS, TERRAIN_CLASSES
from inference import load_bundle, predict_array
from preprocessing import load_image
from visualize import mask_to_color

DATASET_ROOT = Path("final dataset") / "image_enhanced"
CATEGORIES = ["land", "other", "rover_parts"]
OUT_DIR = Path("outputs") / "predictions_new_dataset"
REPORTS_DIR = Path("outputs") / "reports"


def load_manifest() -> Dict[str, List[dict]]:
    """Load classification_manifest.csv grouped by category."""
    manifest_path = DATASET_ROOT / "classification_manifest.csv"
    if not manifest_path.exists():
        return {}
    by_cat: Dict[str, List[dict]] = {c: [] for c in CATEGORIES}
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cat = row.get("Category", "").strip().lower()
            if cat in by_cat:
                by_cat[cat].append(row)
    return by_cat


def find_images(folder: Path) -> List[Path]:
    """Every image in ``folder``, **without duplicates**.

    The NASA archive mixes the ``.JPG`` and ``.jpg`` extensions.  On a
    case-insensitive file system (Windows) ``rglob("*.JPG")`` and
    ``rglob("*.jpg")`` return the *same* files, so naively concatenating the
    two lists processes every image twice - which doubled the reported frame
    count (13 474 instead of 6 737) and doubled the runtime.  The files are
    therefore de-duplicated by their resolved path.
    """
    seen: set = set()
    images: List[Path] = []
    for pattern in ("*.JPG", "*.jpg", "*.jpeg", "*.JPEG", "*.png", "*.PNG"):
        for path in sorted(folder.rglob(pattern)):
            key = str(path.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            images.append(path)
    return sorted(images, key=lambda p: str(p).lower())


def predict_folder(
    bundle, folder: Path, category: str
) -> Tuple[List[dict], int, int]:
    """Predict all images in a folder. Returns (results, ok, fail)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    jpgs = find_images(folder)
    results: List[dict] = []
    ok = 0
    fail = 0

    for jpg in jpgs:
        stem = jpg.stem
        try:
            image = load_image(jpg)
            mask = predict_array(bundle, image)

            # Save class-id mask (pseudo-label) as greyscale PNG
            classes_path = OUT_DIR / f"{stem}_classes.png"
            import cv2

            cv2.imwrite(str(classes_path), mask)

            # Save coloured mask for visual inspection
            color_path = OUT_DIR / f"{stem}_coloured.png"
            cv2.imwrite(str(color_path), cv2.cvtColor(mask_to_color(mask), cv2.COLOR_RGB2BGR))

            # Class distribution
            total = mask.size
            dist = {}
            for terrain in TERRAIN_CLASSES:
                cid = terrain.class_id
                count = int(np.count_nonzero(mask == cid))
                dist[terrain.name] = round(100.0 * count / total, 2) if total else 0.0

            results.append({
                "category": category,
                "file": jpg.name,
                "stem": stem,
                "width": image.shape[1],
                "height": image.shape[0],
                "distribution": dist,
                "classes_png": str(classes_path),
                "coloured_png": str(color_path),
            })
            ok += 1
        except Exception as exc:  # pragma: no cover - defensive
            fail += 1
            results.append({
                "category": category,
                "file": jpg.name,
                "stem": stem,
                "error": str(exc),
            })

    return results, ok, fail


def category_summary(results: List[dict]) -> dict:
    """Aggregate distribution stats per category."""
    summary: Dict[str, dict] = {}
    for cat in CATEGORIES:
        cat_results = [r for r in results if r.get("category") == cat and "distribution" in r]
        if not cat_results:
            continue
        n = len(cat_results)
        avg = {t.name: 0.0 for t in TERRAIN_CLASSES}
        for r in cat_results:
            for t in TERRAIN_CLASSES:
                avg[t.name] += r["distribution"][t.name]
        avg = {k: round(v / n, 2) for k, v in avg.items()}
        summary[cat] = {
            "frames": n,
            "avg_distribution_percent": avg,
        }
    return summary


def main() -> int:
    start = time.perf_counter()

    # Load the trained model
    bundle = load_bundle()
    print(f"Checkpoint : {bundle.checkpoint_path}")
    print(f"Resolution : {bundle.image_size[0]}x{bundle.image_size[1]} px")
    print(f"Calibration: {'applied' if getattr(bundle, 'is_calibrated', False) else 'none'}")
    print(f"TTA        : {getattr(bundle, 'tta', False)}")
    print()

    # Load manifest (optional - for cross-reference)
    manifest = load_manifest()
    manifest_counts = {c: len(v) for c, v in manifest.items()}
    print(f"Manifest entries: {manifest_counts}")
    print()

    all_results: List[dict] = []
    total_ok = 0
    total_fail = 0

    for cat in CATEGORIES:
        folder = DATASET_ROOT / cat
        if not folder.exists():
            print(f"Skipping {cat}: folder not found -> {folder}")
            continue

        print(f"Processing {cat} ({folder}) ...")
        results, ok, fail = predict_folder(bundle, folder, cat)
        all_results.extend(results)
        total_ok += ok
        total_fail += fail
        print(f"  OK: {ok}, FAIL: {fail}")
        print()

    # Write per-image JSON report
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "new_dataset_predictions.json"
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(bundle.checkpoint_path),
        "resolution": [int(bundle.image_size[0]), int(bundle.image_size[1])],
        "calibration_applied": bool(getattr(bundle, "is_calibrated", False)),
        "categories": CATEGORIES,
        "total_images": len(all_results),
        "successful": total_ok,
        "failed": total_fail,
        "category_summary": category_summary(all_results),
        "results": all_results,
    }
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Full JSON report written to: {json_path}")

    # Print category summary table
    print()
    print("=" * 70)
    print("CATEGORY-WISE PREDICTION SUMMARY (average class share %)")
    print("=" * 70)
    header = f"{'Category':<12} {'Frames':>8} " + " ".join(f"{t.name:>8}" for t in TERRAIN_CLASSES)
    print(header)
    print("-" * len(header))
    for cat, summ in category_summary(all_results).items():
        avg = summ["avg_distribution_percent"]
        row = f"{cat:<12} {summ['frames']:>8} " + " ".join(f"{avg[t.name]:>8.2f}" for t in TERRAIN_CLASSES)
        print(row)
    print("=" * 70)

    elapsed = time.perf_counter() - start
    print(f"\nTotal time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Throughput: {total_ok/elapsed:.1f} images/s")
    print(f"\nPseudo-label masks saved to: {OUT_DIR}/")
    print(f"  <stem>_classes.png  - greyscale class-id mask (pseudo-label)")
    print(f"  <stem>_coloured.png - coloured mask for visual inspection")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
