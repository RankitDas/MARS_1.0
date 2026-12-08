"""
build_clahe_dataset.py
======================
Materialise the **CLAHE dataset** on disk.

What it does
------------
The script reads the leakage-free split manifest of the original dataset
(``dataset/processed/split_manifest.csv``), applies the CLAHE + histogram
enhancement of :mod:`src.enhancement` to every **image** (the labels are
untouched - a label is a class id, not a picture, and contrast stretching it
would destroy it), and writes a complete, self-contained dataset to

    C:\\Users\\biswa\\Downloads\\rovernasa\\clahe_dataset

with exactly the same layout the rest of the project expects::

    clahe_dataset/
        train/images/<id>.png        CLAHE enhanced image
        train/labels/<id>.png        the ORIGINAL class-id label
        train/rover_masks/<id>.png   auxiliary mask (rover hardware)
        train/range_masks/<id>.png   auxiliary mask (beyond 30 m)
        val/...
        test/...
        split_manifest.csv           the split, pointing at the CLAHE images
        split_summary.json
        clahe_report.json            measured before/after histogram statistics

Because the layout and the manifest format are identical to the original
dataset, the **standard** training script can consume it unchanged::

    python src/train.py --processed clahe_dataset --run-name unet_clahe ...

Why the images are stored at the native resolution
-------------------------------------------------
CLAHE is a *local* operator: its tiles are defined in pixels of the image it
is applied to.  Applying it to the 1024x1024 frame and then downscaling to
the 128x128 working resolution is **not** the same as applying it to the
already-downscaled frame.  Storing the enhanced frames at their native
resolution keeps the training-time input and the inference-time input
bit-identical (the inference path applies the same enhancement to the raw
uploaded frame and then resizes it), which is what keeps the serving
distribution equal to the training distribution.

Usage
-----
::

    python src/build_clahe_dataset.py
    python src/build_clahe_dataset.py --limit 20        # smoke test
    python src/build_clahe_dataset.py --workers 8
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import PATHS  # noqa: E402

#: Where the CLAHE dataset is written (the user-specified location).
DEFAULT_CLAHE_ROOT = PATHS.root / "clahe_dataset"

#: The columns of the manifest, in order.
MANIFEST_COLUMNS = [
    "sample_id",
    "split",
    "group",
    "image_path",
    "label_path",
    "rover_mask_path",
    "range_mask_path",
    "split_hint",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def safe_name(sample_id: str) -> str:
    """Turn a NASA sample id into a file name.

    The official ids contain forward slashes
    (``msl/ncam/images/edr/NLA_397586934EDR_...``); they are replaced with
    ``__`` so the file stays flat and portable.
    """
    return sample_id.replace("/", "__").replace("\\", "__")


def resolve(path_text: str, root: Path) -> Optional[Path]:
    """Resolve a manifest path (relative to the project root) to an absolute one."""
    if not path_text:
        return None
    candidate = Path(path_text)
    if candidate.is_absolute():
        return candidate
    return (root / candidate).resolve()


def read_manifest(manifest_path: Path) -> List[Dict[str, str]]:
    """Read the split manifest into a list of dictionaries."""
    rows: List[Dict[str, str]] = []
    with open(manifest_path, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append({key: (row.get(key) or "") for key in MANIFEST_COLUMNS})
    return rows


def write_manifest(manifest_path: Path, rows: Sequence[Dict[str, str]]) -> None:
    """Write the split manifest."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in MANIFEST_COLUMNS})


# ---------------------------------------------------------------------------
# The worker
# ---------------------------------------------------------------------------
_WORKER_STATE: Dict[str, object] = {}


def _init_worker(config_dict: Dict[str, object], root: str,
                 clahe_root: str) -> None:
    """Initialise the per-process state (Windows needs this for spawn)."""
    import cv2

    # Each worker is a separate process - keep the OpenCV threading sane.
    cv2.setNumThreads(1)
    from enhancement import ClaheConfig

    _WORKER_STATE["config"] = ClaheConfig.from_dict(config_dict)
    _WORKER_STATE["root"] = Path(root)
    _WORKER_STATE["clahe_root"] = Path(clahe_root)


def _process_row(row: Dict[str, str]) -> Dict[str, object]:
    """Enhance one image and copy the masks; returns a result record."""
    from enhancement import apply_clahe, compare_histograms
    from preprocessing import load_image

    config = _WORKER_STATE["config"]
    root: Path = _WORKER_STATE["root"]
    clahe_root: Path = _WORKER_STATE["clahe_root"]

    sample_id = row["sample_id"]
    split = row["split"]
    name = safe_name(sample_id)

    image_source = resolve(row.get("image_path", ""), root)
    label_source = resolve(row.get("label_path", ""), root)
    rover_source = resolve(row.get("rover_mask_path", ""), root)
    range_source = resolve(row.get("range_mask_path", ""), root)

    if image_source is None or not image_source.exists():
        return {"sample_id": sample_id, "split": split, "ok": False,
                "error": f"image not found: {image_source}"}

    out_image = clahe_root / split / "images" / f"{name}.png"
    out_label = clahe_root / split / "labels" / f"{name}.png"
    out_rover = clahe_root / split / "rover_masks" / f"{name}.png"
    out_range = clahe_root / split / "range_masks" / f"{name}.png"

    try:
        image = load_image(image_source)
        enhanced = apply_clahe(image, config)

        out_image.parent.mkdir(parents=True, exist_ok=True)
        import cv2

        # PNG is lossless: the dataset must not add compression artefacts on
        # top of the contrast stretching.
        ok = cv2.imwrite(str(out_image),
                         cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR))
        if not ok:
            return {"sample_id": sample_id, "split": split, "ok": False,
                    "error": "cv2.imwrite failed for the enhanced image"}

        out_label.parent.mkdir(parents=True, exist_ok=True)
        if label_source and label_source.exists():
            shutil.copyfile(label_source, out_label)
        if rover_source and rover_source.exists():
            out_rover.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(rover_source, out_rover)
        if range_source and range_source.exists():
            out_range.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(range_source, out_range)

        comparison = compare_histograms(image, enhanced)
        return {
            "sample_id": sample_id,
            "split": split,
            "ok": True,
            "image_path": out_image,
            "label_path": out_label if out_label.exists() else None,
            "rover_mask_path": out_rover if out_rover.exists() else None,
            "range_mask_path": out_range if out_range.exists() else None,
            "shape": list(enhanced.shape),
            "histogram": comparison,
        }
    except Exception as exc:  # pragma: no cover - corrupt file guard
        return {"sample_id": sample_id, "split": split, "ok": False,
                "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# The builder
# ---------------------------------------------------------------------------
def build_clahe_dataset(
    processed_dir: Path = PATHS.processed,
    clahe_root: Path = DEFAULT_CLAHE_ROOT,
    config_dict: Optional[Dict[str, object]] = None,
    workers: int = 0,
    limit: int = 0,
    overwrite: bool = False,
) -> Dict[str, object]:
    """Build the whole CLAHE dataset.  Returns the measured report."""
    from enhancement import ClaheConfig

    config_dict = config_dict or ClaheConfig().to_dict()
    config = ClaheConfig.from_dict(config_dict)
    config.validate()

    project_root = PATHS.root
    manifest_path = Path(processed_dir) / "split_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found: {manifest_path}\n"
            "Run:  python src/build_splits.py"
        )

    rows = read_manifest(manifest_path)
    if limit:
        rows = rows[:limit]

    log(f"source manifest : {manifest_path}")
    log(f"target dataset  : {clahe_root}")
    log(f"enhancement     : {config.to_dict()}")
    log(f"frames          : {len(rows)}")

    # The manifest rows carry project-root-relative paths; the worker resolves
    # them against the project root.
    prepared = []
    for row in rows:
        prepared.append(dict(row))

    started = time.time()
    results: List[Dict[str, object]] = []
    workers = workers or max(1, min(8, (os.cpu_count() or 4) - 1))

    if workers <= 1:
        _init_worker(config_dict, str(project_root), str(clahe_root))
        for index, row in enumerate(prepared, start=1):
            results.append(_process_row(row))
            if index % 100 == 0:
                log(f"  {index}/{len(prepared)} frames")
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(config_dict, str(project_root), str(clahe_root)),
        ) as pool:
            for index, result in enumerate(pool.map(_process_row, prepared, chunksize=8), start=1):
                results.append(result)
                if index % 100 == 0:
                    log(f"  {index}/{len(prepared)} frames")

    duration = time.time() - started

    # ---- write the new manifest -------------------------------------------
    new_rows: List[Dict[str, str]] = []
    failures: List[Dict[str, str]] = []

    def _relative(path: Optional[Path]) -> str:
        """Express an output path relative to the project root (portable)."""
        if path is None:
            return ""
        try:
            return str(Path(path).resolve().relative_to(project_root.resolve()))
        except ValueError:
            return str(Path(path).resolve())

    for row, result in zip(prepared, results):
        if not result.get("ok"):
            failures.append({"sample_id": row["sample_id"],
                             "error": str(result.get("error", "unknown"))})
            continue
        new_rows.append({
            "sample_id": row["sample_id"],
            "split": row["split"],
            "group": row.get("group", ""),
            "image_path": _relative(result.get("image_path")),
            "label_path": _relative(result.get("label_path")),
            "rover_mask_path": _relative(result.get("rover_mask_path")),
            "range_mask_path": _relative(result.get("range_mask_path")),
            "split_hint": row.get("split_hint", ""),
        })

    write_manifest(clahe_root / "split_manifest.csv", new_rows)

    # ---- the split summary ------------------------------------------------
    summary: Dict[str, object] = {}
    for split in sorted({r["split"] for r in new_rows}):
        subset = [r for r in new_rows if r["split"] == split]
        summary[split] = {
            "images": len(subset),
            "groups": len({r["group"] for r in subset}),
        }
    (clahe_root / "split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    # ---- the histogram report --------------------------------------------
    histogram_rows = [r["histogram"] for r in results if r.get("ok")]
    report: Dict[str, object] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_manifest": str(manifest_path),
        "source_dataset": str(Path(processed_dir).resolve()),
        "clahe_dataset": str(Path(clahe_root).resolve()),
        "enhancement": config.to_dict(),
        "frames_requested": len(rows),
        "frames_written": len(new_rows),
        "frames_failed": len(failures),
        "failures": failures[:50],
        "split_summary": summary,
        "duration_seconds": round(duration, 1),
        "workers": workers,
    }

    if histogram_rows:
        def _avg(section: str, key: str) -> float:
            return float(np.mean([r[section][key] for r in histogram_rows]))

        report["histogram_before"] = {
            key: _avg("before", key) for key in histogram_rows[0]["before"]
        }
        report["histogram_after"] = {
            key: _avg("after", key) for key in histogram_rows[0]["after"]
        }
        report["histogram_changes"] = {
            "mean_abs_luma_change": float(np.mean([r["mean_abs_luma_change"] for r in histogram_rows])),
            "median_abs_luma_change": float(np.median([r["median_abs_luma_change"] for r in histogram_rows])),
            "entropy_gain_bits": float(np.mean([r["entropy_gain_bits"] for r in histogram_rows])),
            "uniformity_gain": float(np.mean([r["uniformity_gain"] for r in histogram_rows])),
            "chi_square_reduction": float(np.mean([r["chi_square_reduction"] for r in histogram_rows])),
        }
        report["image_shapes"] = {
            "distinct": len({tuple(r["shape"]) for r in results if r.get("ok")}),
            "examples": sorted({tuple(r["shape"]) for r in results if r.get("ok")})[:10],
        }

    (clahe_root / "clahe_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    log(f"done in {duration / 60:.1f} min - "
        f"{len(new_rows)} frames written, {len(failures)} failed")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the CLAHE dataset (histogram-fixed images).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--processed", type=Path, default=PATHS.processed,
                        help="The dataset whose manifest is used as the source.")
    parser.add_argument("--clahe-root", type=Path, default=DEFAULT_CLAHE_ROOT,
                        help="Where the CLAHE dataset is written.")
    parser.add_argument("--clip-limit", type=float, default=2.0,
                        help="CLAHE contrast limit.")
    parser.add_argument("--tile-grid", type=int, nargs=2, default=[8, 8],
                        metavar=("COLS", "ROWS"),
                        help="CLAHE tile grid over the native-resolution frame.")
    parser.add_argument("--blend", type=float, default=0.5,
                        help="How much of the globally equalised image is mixed in.")
    parser.add_argument("--no-histogram-equalize", dest="hist_equalize",
                        action="store_false", default=True,
                        help="Skip the global histogram fixing stage.")
    parser.add_argument("--workers", type=int, default=0,
                        help="Parallel worker processes (0 = auto).")
    parser.add_argument("--limit", type=int, default=0,
                        help="Only process the first N frames (0 = all).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Rebuild even if the target already has frames.")
    args = parser.parse_args(argv)

    from enhancement import ClaheConfig

    config = ClaheConfig(
        clip_limit=args.clip_limit,
        tile_grid_size=(args.tile_grid[0], args.tile_grid[1]),
        histogram_equalize=args.hist_equalize,
        blend=args.blend,
    )

    report = build_clahe_dataset(
        processed_dir=args.processed,
        clahe_root=args.clahe_root,
        config_dict=config.to_dict(),
        workers=args.workers,
        limit=args.limit,
        overwrite=args.overwrite,
    )

    print()
    print("=" * 74)
    print(f"CLAHE dataset written to {report['clahe_dataset']}")
    print("=" * 74)
    print(f"frames written : {report['frames_written']}")
    print(f"frames failed  : {report['frames_failed']}")
    before = report.get("histogram_before", {})
    after = report.get("histogram_after", {})
    if before and after:
        print(f"{'histogram metric':<26}{'before':>14}{'after':>14}")
        print("-" * 54)
        for key in ("mean", "std", "entropy", "uniformity",
                    "chi_square_to_uniform", "clipped_low", "clipped_high",
                    "dynamic_range"):
            print(f"{key:<26}{before[key]:>14.4f}{after[key]:>14.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
