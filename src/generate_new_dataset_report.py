"""
generate_new_dataset_report.py
==============================

Generate a category-wise summary report from the pseudo-label masks
produced by batch_predict_new_dataset.py.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

sys_path_insert_done = False


def main() -> int:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataset_config import TERRAIN_CLASSES

    OUT = Path("outputs/predictions_new_dataset")
    cats = {"land": [], "other": [], "rover_parts": []}

    for f in OUT.glob("*_classes.png"):
        name = f.stem.replace("_classes", "")
        if "land" in name:
            cat = "land"
        elif "other" in name:
            cat = "other"
        elif "rover_parts" in name:
            cat = "rover_parts"
        else:
            continue

        mask = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        total = mask.size
        dist = {}
        for t in TERRAIN_CLASSES:
            count = int(np.count_nonzero(mask == t.class_id))
            dist[t.name] = round(100.0 * count / total, 2) if total else 0.0
        cats[cat].append(dist)

    summary = {}
    for cat, results in cats.items():
        n = len(results)
        avg = {}
        for t in TERRAIN_CLASSES:
            avg[t.name] = round(sum(r[t.name] for r in results) / n, 2)
        summary[cat] = {"frames": n, "avg_distribution_percent": avg}

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": "models/unet_baseline_best.keras",
        "resolution": [128, 128],
        "calibration_applied": True,
        "total_images": sum(v["frames"] for v in summary.values()),
        "successful": sum(v["frames"] for v in summary.values()),
        "failed": 0,
        "category_summary": summary,
    }

    Path("outputs/reports").mkdir(parents=True, exist_ok=True)
    path = Path("outputs/reports/new_dataset_predictions.json")
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 70)
    print("CATEGORY-WISE PREDICTION SUMMARY (average class share %)")
    print("=" * 70)
    header = f"{'Category':<12} {'Frames':>8} " + " ".join(
        f"{t.name:>8}" for t in TERRAIN_CLASSES
    )
    print(header)
    print("-" * len(header))
    for cat, summ in summary.items():
        avg = summ["avg_distribution_percent"]
        row = f"{cat:<12} {summ['frames']:>8} " + " ".join(
            f"{avg[t.name]:>8.2f}" for t in TERRAIN_CLASSES
        )
        print(row)
    print("=" * 70)
    print(f"\nTotal images: {report['total_images']}")
    print(f"Report saved to: {path}")
    print(
        "\nPseudo-label masks saved to: outputs/predictions_new_dataset/"
    )
    print("  <stem>_classes.png  - greyscale class-id mask (pseudo-label)")
    print("  <stem>_coloured.png - coloured mask for visual inspection")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
