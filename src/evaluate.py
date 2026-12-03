"""
evaluate.py
===========
Phase 5 - evaluate the trained U-Net on the held-out test split.

The test split is the **expert-annotated NASA "gold" set** (322 frames drawn
by NASA rover planners and scientists).  It was never touched during training
or model selection, so the numbers produced here are the honest, reportable
ones.

The script writes

* ``outputs/reports/<run>_evaluation_report.json`` - every measured number,
* ``outputs/reports/<run>_confusion_matrix.csv``     - the 4x4 matrix,
* ``outputs/reports/<run>_per_class_metrics.csv``     - one row per class,

and prints a readable summary.  No images are produced: the evaluation is a
purely numerical procedure.

Usage
-----
::

    python src/evaluate.py --run-name unet_baseline
    python src/evaluate.py --split val --limit 50
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import CLASS_ID_TO_SHORT, IGNORE_INDEX, NUM_CLASSES, PATHS  # noqa: E402
from metrics import confusion_matrix, format_metrics_table, metrics_from_confusion  # noqa: E402
from preprocessing import encode_mask, load_mask, resize_mask  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_split(bundle, records: Sequence, split_name: str = "test",
                   limit: int = 0, batch_size: int = 8) -> Dict[str, object]:
    """Run the model over a split and return the measured metrics.

    The comparison happens at the **model's working resolution** (the one
    stored in ``models/preprocessing_config.json``).  This is the same
    resolution at which the loss was computed during training, so the
    reported IoU is exactly the quantity that was optimised.  The ground
    truth is downscaled with ``INTER_NEAREST`` - a class id is never
    interpolated.
    """
    from inference import predict_batch

    selected = list(records)
    if limit:
        selected = selected[:limit]

    work_size = bundle.image_size          # (width, height)
    log(f"Evaluating {len(selected)} frames of the '{split_name}' split "
        f"at {work_size[0]}x{work_size[1]} ...")

    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    per_frame: List[Dict[str, object]] = []
    images: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    ids: List[str] = []

    def flush() -> None:
        nonlocal matrix, images, masks, ids
        if not images:
            return
        predictions = predict_batch(bundle, images, batch_size=batch_size)
        for sample_id, truth, pred in zip(ids, masks, predictions):
            frame_matrix = confusion_matrix(truth, pred, NUM_CLASSES, IGNORE_INDEX)
            matrix += frame_matrix
            frame_metrics = metrics_from_confusion(frame_matrix)
            per_frame.append({
                "sample_id": sample_id,
                "pixel_accuracy": frame_metrics["pixel_accuracy"],
                "mean_iou": frame_metrics["mean_iou"],
                "big_rock_iou": frame_metrics["per_class"]["3"]["iou"],
                "labelled_pixels": int(frame_matrix.sum()),
            })
        images, masks, ids = [], [], []

    for record in selected:
        if record.label_path is None:
            continue
        images.append(_load_image(record.image_path))
        truth = encode_mask(load_mask(record.label_path))
        if truth.shape[:2] != (work_size[1], work_size[0]):
            truth = resize_mask(truth, work_size)
        masks.append(truth)
        ids.append(record.sample_id)
        if len(images) >= batch_size:
            flush()
    flush()

    metrics = metrics_from_confusion(matrix)
    result: Dict[str, object] = {
        "split": split_name,
        "frames_evaluated": len(per_frame),
        "evaluation_resolution": [int(work_size[0]), int(work_size[1])],
        "metrics": metrics,
        "confusion_matrix": matrix.tolist(),
        "per_frame": per_frame,
    }

    # A per-frame summary is useful: it shows how consistent the model is and
    # how many frames contain "big rock" at all.
    big_rock_frames = [f for f in per_frame if f["big_rock_iou"] > 0]
    result["big_rock_summary"] = {
        "frames_with_big_rock_prediction": len(big_rock_frames),
        "mean_iou_on_those_frames": (
            float(np.mean([f["big_rock_iou"] for f in big_rock_frames]))
            if big_rock_frames else 0.0
        ),
        "median_frame_accuracy": float(np.median([f["pixel_accuracy"] for f in per_frame]))
        if per_frame else 0.0,
        "worst_frame_accuracy": float(np.min([f["pixel_accuracy"] for f in per_frame]))
        if per_frame else 0.0,
    }
    return result


def _load_image(path: Path) -> np.ndarray:
    from preprocessing import load_image

    return load_image(Path(path))


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def write_confusion_csv(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true\\predicted"] + [CLASS_ID_TO_SHORT.get(c, str(c))
                                               for c in range(matrix.shape[1])])
        for i, row in enumerate(matrix.tolist()):
            writer.writerow([CLASS_ID_TO_SHORT.get(i, str(i))] + row)


def write_per_class_csv(path: Path, metrics: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    per_class = metrics.get("per_class", {})
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["class_id", "class", "support_pixels", "precision",
                         "recall", "iou", "dice"])
        for key in sorted(per_class, key=lambda k: int(k)):
            row = per_class[key]
            writer.writerow([
                row["class_id"], row["name"], row["support_pixels"],
                f"{row['precision']:.6f}", f"{row['recall']:.6f}",
                f"{row['iou']:.6f}", f"{row['dice']:.6f}",
            ])


def print_summary(result: Dict[str, object], checkpoint: Path) -> None:
    metrics = result["metrics"]
    print()
    print("=" * 74)
    print(f"Evaluation on the '{result['split']}' split "
          f"({result['frames_evaluated']} frames)")
    print("=" * 74)
    print(format_metrics_table(metrics))
    print("-" * 62)
    print("confusion matrix (rows = truth, columns = prediction)")
    matrix = np.asarray(result["confusion_matrix"], dtype=np.int64)
    header = "".join(f"{CLASS_ID_TO_SHORT.get(c, str(c)):>12}" for c in range(NUM_CLASSES))
    print(f"{'true/pred':<12}{header}")
    for i, row in enumerate(matrix.tolist()):
        cells = "".join(f"{value:>12,}" for value in row)
        print(f"{CLASS_ID_TO_SHORT.get(i, str(i)):<12}{cells}")
    summary = result.get("big_rock_summary", {})
    print("-" * 62)
    print(f"big rock detected on   : {summary.get('frames_with_big_rock_prediction')} frames")
    print(f"checkpoint             : {checkpoint}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained U-Net (Phase 5).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--processed", type=Path, default=PATHS.processed)
    parser.add_argument("--models-dir", type=Path, default=PATHS.models)
    parser.add_argument("--reports-dir", type=Path, default=PATHS.reports)
    parser.add_argument("--run-name", type=str, default="",
                        help="Name of the run (defaults to the newest checkpoint).")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--limit", type=int, default=0,
                        help="Evaluate only the first N frames (0 = all).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--calibrated", action="store_true",
                        help="Apply the shipped label-prior correction.  The "
                             "offset is fitted on the expert frames, so this "
                             "score is IN-SAMPLE - use src/calibrate.py for the "
                             "honest, cross-validated number.")
    args = parser.parse_args(argv)

    from data_loader import load_split_records
    from inference import load_bundle

    bundle = load_bundle(args.models_dir, run_name=args.run_name,
                          apply_calibration=args.calibrated)
    log(f"checkpoint: {bundle.checkpoint_path}")
    log(f"resolution: {bundle.image_size}  normalisation: "
        f"{bundle.preprocess_config.normalization}")
    log(f"calibration: {'applied (IN-SAMPLE)' if args.calibrated else 'not applied'}")

    records = load_split_records(args.processed)
    if args.split not in records or not records[args.split]:
        raise SystemExit(f"No records found for the '{args.split}' split.")

    result = evaluate_split(bundle, records[args.split], args.split,
                            limit=args.limit, batch_size=args.batch_size)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(bundle.checkpoint_path),
        "calibration_applied": bool(args.calibrated),
        "preprocess_config": bundle.preprocess_config.to_dict(),
        "model_config": bundle.model_config.to_dict(),
        **result,
    }
    run = args.run_name or bundle.run_name or "model"
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{run}_evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_confusion_csv(reports_dir / f"{run}_confusion_matrix.csv",
                        np.asarray(result["confusion_matrix"]))
    write_per_class_csv(reports_dir / f"{run}_per_class_metrics.csv",
                        result["metrics"])

    print_summary(result, bundle.checkpoint_path)
    print(f"report  : {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
