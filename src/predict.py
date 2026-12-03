"""
predict.py
==========
Phase 7 - run the trained model on one or more images from the command line.

This is the command-line twin of the Streamlit app: it uses the same
:mod:`src.inference` code, so both produce identical masks.

Usage
-----
::

    python src/predict.py --image path/to/frame.jpg
    python src/predict.py --image frame.jpg --out outputs/predictions
    python src/predict.py --split test --limit 10 --out outputs/predictions
    python src/predict.py --benchmark 50

The written masks are **class-id** PNGs (0 soil, 1 bedrock, 2 sand, 3 big
rock) plus, optionally, a coloured PNG that uses the project palette.

With ``--benchmark`` no masks are written; instead the wall-clock latency of
the real inference path is measured and written to
``outputs/reports/inference_benchmark.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import CLASS_ID_TO_SHORT, NUM_CLASSES, PATHS  # noqa: E402


def _log(msg: str) -> None:
    print(msg, flush=True)


def save_mask(mask: np.ndarray, out_dir: Path, stem: str,
              colored: bool = True) -> List[Path]:
    """Write the class-id mask (and optionally the coloured mask) as PNGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    classes_path = out_dir / f"{stem}_classes.png"
    cv2.imwrite(str(classes_path), mask)
    written.append(classes_path)

    if colored:
        from visualize import mask_to_color

        color_path = out_dir / f"{stem}_coloured.png"
        cv2.imwrite(str(color_path), cv2.cvtColor(mask_to_color(mask), cv2.COLOR_RGB2BGR))
        written.append(color_path)
    return written


def describe_distribution(mask: np.ndarray) -> Dict[str, float]:
    """Percentage of pixels per predicted class."""
    total = mask.size
    values, counts = np.unique(mask, return_counts=True)
    lookup = {int(v): int(c) for v, c in zip(values, counts)}
    return {
        CLASS_ID_TO_SHORT.get(c, str(c)): round(100.0 * lookup.get(c, 0) / total, 2)
        if total else 0.0
        for c in range(NUM_CLASSES)
    }


def run_benchmark(bundle, processed: Path, reports_dir: Path,
                  n_frames: int, split: str = "train") -> Dict[str, object]:
    """Measure the wall-clock latency of the real inference path.

    The measurement uses :func:`inference.predict_array` - the same call the
    Streamlit application makes - so the number describes what a user of the
    application actually waits for.
    """
    import time

    from data_loader import load_split_records
    from inference import predict_array
    from preprocessing import load_image

    records = load_split_records(processed)[split][:n_frames]
    if not records:
        raise SystemExit(f"No records found for the '{split}' split.")

    images = [load_image(record.image_path) for record in records]

    # The first call pays for the lazy initialisation of the graph, so it is
    # measured separately and reported on its own.
    start = time.perf_counter()
    predict_array(bundle, images[0])
    warmup_seconds = time.perf_counter() - start

    timings: List[float] = []
    for image in images:
        start = time.perf_counter()
        predict_array(bundle, image)
        timings.append((time.perf_counter() - start) * 1000.0)

    array = np.asarray(timings, dtype=np.float64)
    report: Dict[str, object] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(bundle.checkpoint_path),
        "split": split,
        "frames": len(images),
        "input_resolution": [int(bundle.image_size[0]), int(bundle.image_size[1])],
        "source_resolution": [int(images[0].shape[1]), int(images[0].shape[0])],
        "tta": bool(bundle.tta),
        "calibration_applied": bool(getattr(bundle, "is_calibrated", False)),
        "first_call_ms": round(warmup_seconds * 1000.0, 2),
        "latency_ms_mean": round(float(array.mean()), 2),
        "latency_ms_median": round(float(np.median(array)), 2),
        "latency_ms_p95": round(float(np.percentile(array, 95)), 2),
        "latency_ms_min": round(float(array.min()), 2),
        "latency_ms_max": round(float(array.max()), 2),
        "throughput_images_per_second": round(1000.0 / float(array.mean()), 2),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / "inference_benchmark.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    _log("")
    _log(f"inference benchmark ({len(images)} frames of the '{split}' split)")
    _log(f"  input resolution : {report['input_resolution'][0]}x{report['input_resolution'][1]} px")
    _log(f"  first call       : {report['first_call_ms']:.1f} ms (graph initialisation)")
    _log(f"  latency mean     : {report['latency_ms_mean']:.1f} ms")
    _log(f"  latency median   : {report['latency_ms_median']:.1f} ms")
    _log(f"  latency p95      : {report['latency_ms_p95']:.1f} ms")
    _log(f"  throughput       : {report['throughput_images_per_second']:.2f} images/s")
    _log(f"  written to       : {path}")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Segment Mars images with the trained U-Net (Phase 7).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image", type=Path, default=None,
                        help="A single image file to segment.")
    parser.add_argument("--split", choices=["train", "val", "test"], default=None,
                        help="Segment the first frames of a split instead of a file.")
    parser.add_argument("--limit", type=int, default=1,
                        help="How many frames of the split to segment.")
    parser.add_argument("--models-dir", type=Path, default=PATHS.models)
    parser.add_argument("--reports-dir", type=Path, default=PATHS.reports)
    parser.add_argument("--processed", type=Path, default=PATHS.processed)
    parser.add_argument("--out", type=Path, default=PATHS.outputs / "predictions",
                        help="Folder for the written masks.")
    parser.add_argument("--no-color", dest="color", action="store_false", default=True,
                        help="Only write the class-id mask.")
    parser.add_argument("--json", dest="as_json", action="store_true",
                        help="Print the result as JSON.")
    parser.add_argument("--benchmark", type=int, default=0,
                        help="Time N predictions on the test split and write "
                             "the measured latency to the reports folder.  No "
                             "masks are written in this mode.")
    args = parser.parse_args(argv)

    if args.image is None and args.split is None and not args.benchmark:
        parser.error("Either --image or --split must be given.")

    from inference import load_bundle, predict_array

    bundle = load_bundle(args.models_dir)
    _log(f"checkpoint : {bundle.checkpoint_path}")
    _log(f"resolution : {bundle.image_size[0]}x{bundle.image_size[1]}")
    if getattr(bundle, "is_calibrated", False):
        _log("calibration: label-prior correction applied")
    if getattr(bundle, "tta", False):
        _log("tta        : horizontal flip")

    results: List[Dict[str, object]] = []
    images: List[tuple] = []

    if args.benchmark:
        # A pure timing measurement - no masks are written.
        run_benchmark(bundle, args.processed, args.reports_dir,
                      args.benchmark, split=args.split or "train")
        return 0

    if args.image is not None:
        if not args.image.exists():
            _log(f"ERROR: file not found: {args.image}")
            return 1
        from preprocessing import load_image

        images.append((args.image.stem, load_image(args.image)))
    else:
        from data_loader import load_split_records

        records = load_split_records(args.processed)[args.split][:args.limit]
        if not records:
            _log(f"ERROR: no records found for the '{args.split}' split.")
            return 1
        from preprocessing import load_image

        for record in records:
            images.append((record.sample_id.replace("/", "_"), load_image(record.image_path)))

    for stem, image in images:
        mask = predict_array(bundle, image)
        written = save_mask(mask, args.out, stem, colored=args.color)
        distribution = describe_distribution(mask)
        results.append({
            "sample_id": stem,
            "image_size": [int(image.shape[1]), int(image.shape[0])],
            "distribution_percent": distribution,
            "files": [str(p) for p in written],
        })
        if not args.as_json:
            _log("")
            _log(f"{stem}  ({image.shape[1]}x{image.shape[0]} px)")
            for name, share in distribution.items():
                _log(f"    {name:<9}: {share:6.2f} %")
            for path in written:
                _log(f"    -> {path}")

    if args.as_json:
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
