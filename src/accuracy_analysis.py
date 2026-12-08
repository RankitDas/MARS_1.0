"""
accuracy_analysis.py
====================
Turn the training history and the evaluation report into the two artefacts
the project needs for a model review:

1. **The accuracy vector** - the per-epoch validation accuracy / mean IoU
   series of a run, plus the first and second difference of that series.
   The *accuracy curvature* (the second difference) says how fast the
   accuracy gain is accelerating or decelerating: a positive curvature means
   the model is still picking up speed, a negative one means it has started
   to plateau, and a sign change marks the knee of the learning curve.

2. **The image accuracy curvature** - the same idea applied *per image*:
   the accuracy of every frame of the evaluation split, ordered along the
   drive (the frames of one Mars drive are consecutive in the manifest),
   together with the local curvature of that sequence.  It shows where in
   the drive the model is confidently wrong - the "hard frames" - which is
   far more actionable than a single aggregate number.

Everything is written as JSON and CSV.  **No figures are produced**: the
numbers are the deliverable.

Usage
-----
::

    python src/accuracy_analysis.py --run-name unet_orig_retrain
    python src/accuracy_analysis.py --run-name unet_clahe --compare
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

from dataset_config import CLASS_ID_TO_SHORT, PATHS  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def first_difference(series: Sequence[float]) -> List[float]:
    """The first difference of a series (the slope between consecutive points)."""
    values = [float(v) for v in series]
    if len(values) < 2:
        return []
    return [values[i + 1] - values[i] for i in range(len(values) - 1)]


def second_difference(series: Sequence[float]) -> List[float]:
    """The second difference of a series (the discrete curvature).

    ``d2[i] = d1[i+1] - d1[i]`` - the curvature at the *middle* sample of the
    three that produced it, so the result has ``len(series) - 2`` entries.
    """
    first = first_difference(series)
    if len(first) < 2:
        return []
    return [first[i + 1] - first[i] for i in range(len(first) - 1)]


def curvature_summary(series: Sequence[float]) -> Dict[str, object]:
    """Summarise the curvature of a series."""
    curvature = second_difference(series)
    if not curvature:
        return {"n_points": len(series), "curvature": []}
    positive = sum(1 for c in curvature if c > 0)
    negative = sum(1 for c in curvature if c < 0)
    sign_changes = sum(1 for a, b in zip(curvature, curvature[1:])
                       if (a > 0) != (b > 0))
    peak = int(np.argmax(np.abs(curvature)))
    return {
        "n_points": len(series),
        "curvature": curvature,
        "mean_curvature": float(np.mean(curvature)),
        "std_curvature": float(np.std(curvature)),
        "max_abs_curvature": float(np.max(np.abs(curvature))),
        "max_abs_curvature_epoch": peak + 2,      # 1-based epoch of the peak
        "n_positive": positive,
        "n_negative": negative,
        "n_sign_changes": sign_changes,
        "knee_epoch": _knee_epoch(series),
    }


def _knee_epoch(series: Sequence[float]) -> Optional[int]:
    """The epoch where the accuracy gain starts to fall below half its peak.

    This is the point where the model has extracted most of what it can from
    the data and further epochs buy very little.  It is the "stop here"
    recommendation of the learning curve, measured rather than guessed.
    """
    gains = first_difference(series)
    if len(gains) < 3:
        return None
    positive = [g for g in gains if g > 0]
    if not positive:
        return None
    threshold = 0.5 * max(positive)
    for index, gain in enumerate(gains):
        if gain < threshold:
            return index + 2      # 1-based epoch
    return None


def load_history(report_path: Path) -> Dict[str, object]:
    """Read a training report and return its history dictionary."""
    if not report_path.exists():
        raise FileNotFoundError(f"Training report not found: {report_path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def load_evaluation(report_path: Path) -> Dict[str, object]:
    """Read an evaluation report."""
    if not report_path.exists():
        raise FileNotFoundError(f"Evaluation report not found: {report_path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. The accuracy vector
# ---------------------------------------------------------------------------
def build_accuracy_vector(history: Dict[str, object]) -> Dict[str, object]:
    """The per-epoch accuracy series and their curvature."""
    raw = history.get("history", {})
    metrics = [k for k in raw if k.startswith("val_") or k in
               ("loss", "masked_accuracy", "mean_iou")]

    vectors: Dict[str, object] = {}
    for key in sorted(metrics):
        series = [float(v) for v in raw.get(key, [])]
        if not series:
            continue
        vectors[key] = {
            "series": series,
            "first_difference": first_difference(series),
            **curvature_summary(series),
        }

    best_epoch = history.get("best_epoch")
    return {
        "best_epoch": best_epoch,
        "best": history.get("best", {}),
        "epochs": len(next(iter(raw.values()), [])),
        "vectors": vectors,
    }


# ---------------------------------------------------------------------------
# 2. The per-image accuracy curvature
# ---------------------------------------------------------------------------
def build_image_accuracy_vector(evaluation: Dict[str, object]) -> Dict[str, object]:
    """The per-frame accuracy of the evaluation split and its local curvature."""
    frames = list(evaluation.get("per_frame", []))
    if not frames:
        return {"n_frames": 0, "frames": [], "curvature": []}

    accuracy = np.array([float(f["pixel_accuracy"]) for f in frames])
    mean_iou = np.array([float(f["mean_iou"]) for f in frames])
    big_rock = np.array([float(f["big_rock_iou"]) for f in frames])

    # The curvature of the accuracy *along the drive*.  A centred moving
    # average removes the frame-to-frame noise first, so the curvature
    # reflects the shape of the drive rather than the sensor.
    window = 5
    smoothed = np.convolve(accuracy, np.ones(window) / window, mode="valid")

    curvature = []
    for i in range(1, len(smoothed) - 1):
        curvature.append(float(smoothed[i - 1] - 2.0 * smoothed[i] + smoothed[i + 1]))

    # The hard frames: the ones where the accuracy is far below the median.
    median_accuracy = float(np.median(accuracy))
    hard = np.where(accuracy < median_accuracy - 0.15)[0]

    return {
        "n_frames": len(frames),
        "accuracy_statistics": {
            "mean": float(accuracy.mean()),
            "median": median_accuracy,
            "std": float(accuracy.std()),
            "min": float(accuracy.min()),
            "max": float(accuracy.max()),
            "p05": float(np.percentile(accuracy, 5)),
            "p25": float(np.percentile(accuracy, 25)),
            "p75": float(np.percentile(accuracy, 75)),
            "p95": float(np.percentile(accuracy, 95)),
        },
        "mean_iou_statistics": {
            "mean": float(mean_iou.mean()),
            "median": float(np.median(mean_iou)),
            "std": float(mean_iou.std()),
            "min": float(mean_iou.min()),
        },
        "big_rock_statistics": {
            "frames_with_nonzero_iou": int(np.count_nonzero(big_rock)),
            "mean_iou_when_nonzero": float(big_rock[big_rock > 0].mean())
            if np.any(big_rock > 0) else 0.0,
        },
        "smoothing_window": window,
        "smoothed_accuracy": [float(v) for v in smoothed],
        "curvature": curvature,
        "curvature_statistics": {
            "mean": float(np.mean(curvature)) if curvature else 0.0,
            "std": float(np.std(curvature)) if curvature else 0.0,
            "max_abs": float(np.max(np.abs(curvature))) if curvature else 0.0,
        },
        "n_hard_frames": int(len(hard)),
        "frames": [
            {
                "index": i,
                "sample_id": frames[i]["sample_id"],
                "pixel_accuracy": float(accuracy[i]),
                "mean_iou": float(mean_iou[i]),
                "big_rock_iou": float(big_rock[i]),
                "labelled_pixels": int(frames[i].get("labelled_pixels", 0)),
                "curvature": (float(curvature[i - 1]) if 1 <= i <= len(curvature) else None),
                "is_hard_frame": bool(i in set(hard.tolist())),
            }
            for i in range(len(frames))
        ],
    }


# ---------------------------------------------------------------------------
# 3. Reporting
# ---------------------------------------------------------------------------
def write_accuracy_csv(path: Path, vector: Dict[str, object]) -> None:
    """Write the per-epoch accuracy series as a CSV table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    vectors = vector.get("vectors", {})
    keys = [k for k in ("loss", "masked_accuracy", "mean_iou",
                        "val_loss", "val_masked_accuracy", "val_mean_iou",
                        "val_iou_soil", "val_iou_bedrock", "val_iou_sand",
                        "val_iou_big_rock") if k in vectors]

    epochs = max((len(vectors[k]["series"]) for k in keys), default=0)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch"] + keys +
                         [f"curvature_{k}" for k in keys])
        for epoch in range(epochs):
            row: List[object] = [epoch + 1]
            for key in keys:
                series = vectors[key]["series"]
                row.append(f"{series[epoch]:.6f}" if epoch < len(series) else "")
            for key in keys:
                curvature = vectors[key].get("curvature", [])
                # The curvature at index i belongs to epoch i+2.
                index = epoch - 1
                row.append(f"{curvature[index]:.6f}" if 0 <= index < len(curvature) else "")
            writer.writerow(row)


def write_image_accuracy_csv(path: Path, vector: Dict[str, object]) -> None:
    """Write the per-frame accuracy table as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "sample_id", "pixel_accuracy", "mean_iou",
                         "big_rock_iou", "labelled_pixels", "curvature",
                         "is_hard_frame"])
        for frame in vector.get("frames", []):
            curvature = frame.get("curvature")
            writer.writerow([
                frame["index"],
                frame["sample_id"],
                f"{frame['pixel_accuracy']:.6f}",
                f"{frame['mean_iou']:.6f}",
                f"{frame['big_rock_iou']:.6f}",
                frame["labelled_pixels"],
                f"{curvature:.6f}" if curvature is not None else "",
                int(frame["is_hard_frame"]),
            ])


def print_accuracy_vector(vector: Dict[str, object], title: str) -> None:
    """Print the accuracy vector and its curvature as a readable table."""
    vectors = vector.get("vectors", {})
    print()
    print("=" * 84)
    print(f"ACCURACY VECTOR - {title}")
    print("=" * 84)
    print(f"epochs: {vector.get('epochs')}   best epoch: {vector.get('best_epoch')}")
    print()
    print(f"{'metric':<22}{'series (first 6)':<42}{'knee':>6}{'sign ch.':>10}")
    print("-" * 84)
    for key in ("val_loss", "val_masked_accuracy", "val_mean_iou",
                "val_iou_soil", "val_iou_bedrock", "val_iou_sand",
                "val_iou_big_rock"):
        if key not in vectors:
            continue
        entry = vectors[key]
        series = entry["series"]
        head = ", ".join(f"{v:.4f}" for v in series[:6])
        if len(series) > 6:
            head += ", ..."
        knee = entry.get("knee_epoch")
        print(f"{key:<22}{head:<42}{str(knee):>6}{entry.get('n_sign_changes', 0):>10}")
    print()


def print_image_accuracy(vector: Dict[str, object], title: str) -> None:
    """Print the per-image accuracy statistics."""
    if not vector.get("n_frames"):
        return
    stats = vector["accuracy_statistics"]
    print("=" * 84)
    print(f"IMAGE ACCURACY CURVATURE - {title}")
    print("=" * 84)
    print(f"frames            : {vector['n_frames']}")
    print(f"mean accuracy     : {stats['mean'] * 100:.2f} %")
    print(f"median accuracy   : {stats['median'] * 100:.2f} %")
    print(f"std               : {stats['std'] * 100:.2f} pp")
    print(f"min / max         : {stats['min'] * 100:.2f} % / {stats['max'] * 100:.2f} %")
    print(f"p05 / p95         : {stats['p05'] * 100:.2f} % / {stats['p95'] * 100:.2f} %")
    print(f"hard frames       : {vector['n_hard_frames']} "
          f"(accuracy > 15 pp below the median)")
    print(f"curvature mean    : {vector['curvature_statistics']['mean']:+.6f}")
    print(f"curvature std     : {vector['curvature_statistics']['std']:.6f}")
    print(f"curvature max |.| : {vector['curvature_statistics']['max_abs']:.6f}")
    print()


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------
def analyse_run(run_name: str,
                reports_dir: Path = PATHS.reports,
                split: str = "test") -> Dict[str, object]:
    """Build the accuracy vector and the image accuracy vector of one run."""
    training_report = reports_dir / f"{run_name}_training_report.json"
    evaluation_report = reports_dir / f"{run_name}_evaluation_report.json"

    history = load_history(training_report)
    accuracy_vector = build_accuracy_vector(history)

    image_vector: Dict[str, object] = {"n_frames": 0, "frames": [], "curvature": []}
    evaluation_summary: Dict[str, object] = {}
    if evaluation_report.exists():
        evaluation = load_evaluation(evaluation_report)
        image_vector = build_image_accuracy_vector(evaluation)
        metrics = evaluation.get("metrics", {})
        evaluation_summary = {
            "split": evaluation.get("split"),
            "frames_evaluated": evaluation.get("frames_evaluated"),
            "calibration_applied": evaluation.get("calibration_applied"),
            "mean_iou": metrics.get("mean_iou"),
            "pixel_accuracy": metrics.get("pixel_accuracy"),
            "per_class_iou": {
                CLASS_ID_TO_SHORT.get(int(key), str(key)): value.get("iou")
                for key, value in (metrics.get("per_class") or {}).items()
            },
            "confusion_matrix": evaluation.get("confusion_matrix"),
        }
    else:
        log(f"no evaluation report for '{run_name}' - "
            f"run src/evaluate.py --run-name {run_name} first")

    return {
        "run_name": run_name,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "training_report": str(training_report),
        "evaluation_report": str(evaluation_report) if evaluation_report.exists() else None,
        "accuracy_vector": accuracy_vector,
        "image_accuracy_vector": image_vector,
        "evaluation_summary": evaluation_summary,
    }


def compare_runs(analyses: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Compare the runs that were analysed."""
    rows = []
    for analysis in analyses:
        vectors = analysis["accuracy_vector"].get("vectors", {})
        summary = analysis.get("evaluation_summary", {})
        image = analysis.get("image_accuracy_vector", {})
        rows.append({
            "run_name": analysis["run_name"],
            "best_epoch": analysis["accuracy_vector"].get("best_epoch"),
            "val_masked_accuracy_best": (vectors.get("val_masked_accuracy", {})
                                         .get("series", [None])[
                                             max(0, (analysis["accuracy_vector"]
                                                     .get("best_epoch") or 1) - 1)]),
            "val_mean_iou_best": (vectors.get("val_mean_iou", {})
                                  .get("series", [None])[
                                      max(0, (analysis["accuracy_vector"]
                                              .get("best_epoch") or 1) - 1)]),
            "knee_epoch_val_accuracy": vectors.get("val_masked_accuracy", {})
            .get("knee_epoch"),
            "test_mean_iou": summary.get("mean_iou"),
            "test_pixel_accuracy": summary.get("pixel_accuracy"),
            "image_accuracy_mean": (image.get("accuracy_statistics") or {}).get("mean"),
            "n_hard_frames": image.get("n_hard_frames"),
        })
    return {"runs": rows}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the accuracy vector and the image accuracy curvature.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-name", type=str, action="append", default=[],
                        help="The run to analyse (can be given several times).")
    parser.add_argument("--reports-dir", type=Path, default=PATHS.reports)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--compare", action="store_true",
                        help="Write a comparison table of all analysed runs.")
    args = parser.parse_args(argv)

    run_names = args.run_name or ["unet_orig_retrain"]
    analyses = []
    for run_name in run_names:
        log(f"analysing '{run_name}' ...")
        analysis = analyse_run(run_name, args.reports_dir, args.split)
        analyses.append(analysis)

        out_path = args.reports_dir / f"{run_name}_accuracy_analysis.json"
        out_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
        write_accuracy_csv(args.reports_dir / f"{run_name}_accuracy_vector.csv",
                           analysis["accuracy_vector"])
        write_image_accuracy_csv(args.reports_dir / f"{run_name}_image_accuracy.csv",
                                 analysis["image_accuracy_vector"])

        print_accuracy_vector(analysis["accuracy_vector"], run_name)
        print_image_accuracy(analysis["image_accuracy_vector"], run_name)
        log(f"written: {out_path}")

    if args.compare and len(analyses) > 1:
        comparison = compare_runs(analyses)
        path = args.reports_dir / "accuracy_analysis_comparison.json"
        path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        print()
        print("=" * 84)
        print("COMPARISON")
        print("=" * 84)
        for row in comparison["runs"]:
            miou = row.get("test_mean_iou")
            acc = row.get("test_pixel_accuracy")
            print(f"{row['run_name']:<24}"
                  f"test mIoU: {(miou * 100 if isinstance(miou, float) else 0):>6.2f} %   "
                  f"test acc: {(acc * 100 if isinstance(acc, float) else 0):>6.2f} %   "
                  f"knee epoch: {row.get('knee_epoch_val_accuracy')}")
        log(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
