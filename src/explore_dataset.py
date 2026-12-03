"""
explore_dataset.py
==================
Phase 1 - exploratory data analysis for NASA AI4Mars.

What this script does
---------------------
1. Discovers every (image, mask) pair below a given root folder.
2. For each pair it checks the annotation for problems:
      * mask file missing entirely,
      * image and mask have different resolutions,
      * mask contains values that are not part of the AI4Mars encoding,
      * mask contains no annotated pixel at all.
3. Computes the **class distribution** in two complementary ways:
      * by *pixel*  - what fraction of all labelled pixels is soil/sand/...,
      * by *image*  - in how many images does each class appear at all.
   The two views expose the class imbalance far better than either alone.
4. Writes a JSON report, a CSV class table and a set of figures.

Everything printed here is *measured*, never assumed.

Usage
-----
::

    python src/explore_dataset.py --root dataset/sample_subset
    python src/explore_dataset.py --root dataset/raw/ai4mars-dataset-merged-0.6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import (  # noqa: E402
    CLASS_ID_TO_NAME,
    IGNORE_INDEX,
    NUM_CLASSES,
    PATHS,
    TERRAIN_CLASSES,
    VALID_LABEL_VALUES,
)
from dataset_index import Sample, discover  # noqa: E402
from visualize import mask_to_color, overlay_mask  # noqa: E402


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def read_image(path: Path):
    """Read an image as a numpy array (RGB uint8). Returns None on failure."""
    try:
        import cv2

        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except ImportError:  # pragma: no cover
        from PIL import Image

        return np.array(Image.open(path).convert("RGB"))


def read_mask(path: Path) -> Optional[np.ndarray]:
    """Read a label mask and return it as a 2-D array of raw label values."""
    try:
        import cv2

        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None
    except ImportError:  # pragma: no cover
        from PIL import Image

        raw = np.array(Image.open(path))
    if raw is None:
        return None
    if raw.ndim == 3:
        # The masks are greyscale; some tools store them as RGB or RGBA.
        raw = raw[..., 0]
    return raw


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------
class DatasetAudit:
    """Collects statistics while walking through the dataset."""

    def __init__(self) -> None:
        self.n_samples = 0
        self.n_with_label = 0
        self.n_missing_label = 0
        self.n_size_mismatch = 0
        self.n_invalid_values = 0
        self.n_empty_mask = 0
        self.n_unreadable = 0

        self.pixel_counts: Counter = Counter()
        self.image_presence: Counter = Counter()
        self.invalid_value_counts: Counter = Counter()
        self.null_pixels = 0
        self.total_pixels = 0
        self.image_shapes: Counter = Counter()
        self.mask_shapes: Counter = Counter()
        self.split_counts: Counter = Counter()
        self.source_counts: Counter = Counter()
        self.problem_examples: Dict[str, List[str]] = defaultdict(list)

    # -- per sample ---------------------------------------------------------
    def add(self, sample: Sample) -> None:
        self.n_samples += 1
        self.split_counts[sample.split_hint] += 1
        self.source_counts[sample.source] += 1

        if not sample.has_label():
            self.n_missing_label += 1
            self._record("missing_label", sample.sample_id)
            return

        image = read_image(sample.image_path)
        mask = read_mask(sample.label_path)  # type: ignore[arg-type]
        if image is None or mask is None:
            self.n_unreadable += 1
            self._record("unreadable", sample.sample_id)
            return

        self.n_with_label += 1
        self.image_shapes[image.shape[:2]] += 1
        self.mask_shapes[mask.shape] += 1

        if image.shape[:2] != mask.shape:
            self.n_size_mismatch += 1
            self._record("size_mismatch", sample.sample_id)

        values, counts = np.unique(mask, return_counts=True)
        self.total_pixels += int(mask.size)
        mask_has_invalid = False
        present_here = 0
        for value, count in zip(values, counts):
            value = int(value)
            if value in VALID_LABEL_VALUES:
                self.pixel_counts[value] += int(count)
                if value == IGNORE_INDEX:
                    self.null_pixels += int(count)
                else:
                    present_here += 1
            else:
                self.invalid_value_counts[value] += int(count)
                mask_has_invalid = True
                self._record("invalid_value", f"{sample.sample_id}: value {value}")

        if mask_has_invalid:
            self.n_invalid_values += 1

        for class_id in range(NUM_CLASSES):
            if class_id in values.tolist():
                self.image_presence[class_id] += 1

        if present_here == 0:
            self.n_empty_mask += 1
            self._record("empty_mask", sample.sample_id)

    def _record(self, category: str, example: str) -> None:
        if len(self.problem_examples[category]) < 10:
            self.problem_examples[category].append(example)

    # -- derived statistics -------------------------------------------------
    def labelled_pixels(self) -> int:
        return sum(self.pixel_counts.get(c, 0) for c in range(NUM_CLASSES))

    def class_pixel_share(self) -> Dict[int, float]:
        total = self.labelled_pixels()
        if total == 0:
            return {c: 0.0 for c in range(NUM_CLASSES)}
        return {c: 100.0 * self.pixel_counts.get(c, 0) / total for c in range(NUM_CLASSES)}

    def class_image_share(self) -> Dict[int, float]:
        total = self.n_with_label
        if total == 0:
            return {c: 0.0 for c in range(NUM_CLASSES)}
        return {c: 100.0 * self.image_presence.get(c, 0) / total for c in range(NUM_CLASSES)}

    def imbalance_ratio(self) -> float:
        shares = [v for v in self.class_pixel_share().values() if v > 0]
        if len(shares) < 2:
            return float("nan")
        return max(shares) / min(shares)

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_samples": self.n_samples,
            "n_with_label": self.n_with_label,
            "n_missing_label": self.n_missing_label,
            "n_unreadable": self.n_unreadable,
            "n_size_mismatch": self.n_size_mismatch,
            "n_masks_with_invalid_values": self.n_invalid_values,
            "n_empty_masks": self.n_empty_mask,
            "total_pixels": self.total_pixels,
            "null_pixels": self.null_pixels,
            "null_pixel_percent": (100.0 * self.null_pixels / self.total_pixels)
            if self.total_pixels else 0.0,
            "pixel_counts": {str(k): int(v) for k, v in sorted(self.pixel_counts.items())},
            "class_pixel_percent": {CLASS_ID_TO_NAME[c]: round(v, 4)
                                    for c, v in self.class_pixel_share().items()},
            "class_image_percent": {CLASS_ID_TO_NAME[c]: round(v, 4)
                                    for c, v in self.class_image_share().items()},
            "class_images_containing": {CLASS_ID_TO_NAME[c]: int(self.image_presence.get(c, 0))
                                        for c in range(NUM_CLASSES)},
            "imbalance_ratio_max_over_min": (None if np.isnan(self.imbalance_ratio())
                                             else round(self.imbalance_ratio(), 3)),
            "invalid_value_counts": {str(k): int(v)
                                     for k, v in sorted(self.invalid_value_counts.items())},
            "image_shapes": {f"{h}x{w}": int(c) for (h, w), c in self.image_shapes.items()},
            "mask_shapes": {f"{h}x{w}": int(c) for (h, w), c in self.mask_shapes.items()},
            "split_counts": dict(self.split_counts),
            "source_counts": dict(self.source_counts),
            "problem_examples": {k: v for k, v in self.problem_examples.items()},
        }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def select_diverse_samples(samples: Sequence[Sample], n_show: int = 8) -> List[Sample]:
    """Pick a visually informative subset: cover as many classes as possible.

    Simply taking the first N samples usually yields N near-identical images
    (the NASA product ids start with the oldest frames of one drive).  A
    greedy coverage-based selection gives a much more representative figure
    for the report.
    """
    usable = [s for s in samples if s.has_label()]
    if not usable:
        return []

    # Pre-compute the class set of each candidate (cheap: one unique() call).
    candidates: List[Tuple[Sample, set]] = []
    for sample in usable:
        mask = read_mask(sample.label_path)  # type: ignore[arg-type]
        if mask is None:
            continue
        present = {int(v) for v in np.unique(mask)} & set(range(NUM_CLASSES))
        candidates.append((sample, present))

    chosen: List[Sample] = []
    covered: set = set()
    remaining = list(candidates)

    while remaining and len(chosen) < n_show:
        if not covered:
            best = max(remaining, key=lambda sc: (len(sc[1]), -len(sc[0].sample_id)))
        else:
            best = max(remaining, key=lambda sc: (len(sc[1] - covered), len(sc[1])))
        chosen.append(best[0])
        covered |= best[1]
        remaining.remove(best)
    return chosen


def make_figures(samples: Sequence[Sample], audit: DatasetAudit,
                 out_dir: Path, n_show: int = 8) -> List[Path]:
    """Create the Phase-1 figures and return their paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", palette="rocket")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    # 1. pixel distribution -------------------------------------------------
    shares = audit.class_pixel_share()
    names = [CLASS_ID_TO_NAME[c] for c in range(NUM_CLASSES)]
    values = [shares[c] for c in range(NUM_CLASSES)]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(names, values, color=["#D9A441", "#8C6D46", "#E7C87A", "#C1443A"])
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{v:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Share of annotated pixels (%)")
    ax.set_title("AI4Mars terrain distribution by PIXEL")
    ax.set_ylim(0, max(values) * 1.18 if values else 1)
    fig.tight_layout()
    p = out_dir / "01_class_distribution_by_pixel.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # 2. image presence -----------------------------------------------------
    image_shares = audit.class_image_share()
    values2 = [image_shares[c] for c in range(NUM_CLASSES)]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(names, values2, color=["#D9A441", "#8C6D46", "#E7C87A", "#C1443A"])
    for bar, v in zip(bars, values2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{v:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Share of images containing the class (%)")
    ax.set_title("AI4Mars terrain distribution by IMAGE")
    ax.set_ylim(0, max(values2) * 1.18 if values2 else 1)
    fig.tight_layout()
    p = out_dir / "02_class_distribution_by_image.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # 3. image / mask / overlay grid ---------------------------------------
    usable = select_diverse_samples(samples, n_show=n_show)
    if usable:
        n = len(usable)
        fig, axes = plt.subplots(3, n, figsize=(3.0 * n, 9.0))
        if n == 1:
            axes = axes.reshape(3, 1)
        for j, sample in enumerate(usable):
            image = read_image(sample.image_path)
            mask = read_mask(sample.label_path)  # type: ignore[arg-type]
            if image is None or mask is None:
                continue
            present = sorted(set(int(v) for v in np.unique(mask)) & set(range(NUM_CLASSES)))
            title = "\n".join(CLASS_ID_TO_NAME[c] for c in present) or "no label"
            axes[0, j].imshow(image)
            axes[0, j].set_title(f"{sample.sample_id.split('/')[-1][:16]}\n{title}",
                                 fontsize=7)
            axes[1, j].imshow(mask_to_color(mask))
            axes[2, j].imshow(overlay_mask(image, mask, alpha=0.6))
            for row in range(3):
                axes[row, j].axis("off")
        for row, label in enumerate(["Original image", "Ground-truth mask", "Overlay"]):
            axes[row, 0].set_ylabel(label)
            axes[row, 0].axis("on")
            axes[row, 0].set_xticks([])
            axes[row, 0].set_yticks([])
        fig.suptitle("AI4Mars sample images and their ground-truth segmentation masks\n"
                     "(soil #D9A441 | bedrock #8C6D46 | sand #E7C87A | big rock #C1443A | NULL #2B2B2B)",
                     fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        p = out_dir / "03_sample_image_mask_overlay.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p)

    # 4. mask value histogram ----------------------------------------------
    if audit.pixel_counts:
        vals = sorted(audit.pixel_counts.keys())
        counts = [audit.pixel_counts[v] for v in vals]
        labels = [("NULL (255)" if v == IGNORE_INDEX else f"{v} = {CLASS_ID_TO_NAME[v]}")
                  for v in vals]
        fig, ax = plt.subplots(figsize=(9, 4.8))
        bars = ax.bar(range(len(vals)), counts, color="#7A5C9E")
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        for bar, c in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{c:,}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("Number of pixels")
        ax.set_title("Raw pixel values found inside the label masks")
        ax.set_yscale("log")
        fig.tight_layout()
        p = out_dir / "04_mask_value_histogram.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)

    # 5. image resolution distribution -------------------------------------
    if audit.image_shapes:
        labels = [f"{h}x{w}" for (h, w) in audit.image_shapes]
        counts = list(audit.image_shapes.values())
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.barh(labels, counts, color="#2F6690")
        ax.set_xlabel("Number of images")
        ax.set_title("Resolution distribution of the EDR images")
        fig.tight_layout()
        p = out_dir / "05_image_resolution_distribution.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)

    # 6. NULL pixel fraction per image -------------------------------------
    null_fractions: List[float] = []
    for sample in samples:
        if not sample.has_label():
            continue
        mask = read_mask(sample.label_path)  # type: ignore[arg-type]
        if mask is None or mask.size == 0:
            continue
        null_fractions.append(float((mask == IGNORE_INDEX).mean()))
    if null_fractions:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.hist(null_fractions, bins=30, color="#B5651D", edgecolor="white")
        ax.set_xlabel("Fraction of NULL (unlabelled) pixels per image")
        ax.set_ylabel("Number of images")
        ax.set_title("How much of each image is unlabelled")
        fig.tight_layout()
        p = out_dir / "06_null_pixel_fraction.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)

    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Explore the NASA AI4Mars dataset (Phase 1 EDA).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", type=Path, default=PATHS.sample_subset,
                        help="Folder containing the dataset.")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Limit the number of samples (0 = all).")
    parser.add_argument("--out", type=Path, default=PATHS.reports,
                        help="Where to write the JSON/CSV reports.")
    parser.add_argument("--figures", type=Path, default=PATHS.figures,
                        help="Where to write the figures.")
    parser.add_argument("--no-figures", action="store_true",
                        help="Skip figure generation.")
    args = parser.parse_args(argv)

    PATHS.ensure()
    log(f"Scanning {args.root} ...")
    samples = discover(args.root)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    if not samples:
        log(f"No samples found under {args.root}.")
        log("Run  python src/download_dataset.py --source huggingface --train-samples 500 --test-samples 322")
        return 1
    log(f"Found {len(samples):,} samples - starting audit ...")

    audit = DatasetAudit()
    t0 = time.time()
    for i, sample in enumerate(samples, start=1):
        audit.add(sample)
        if i % 500 == 0:
            log(f"  audited {i:,}/{len(samples):,} ({time.time() - t0:.0f}s)")
    log(f"Audit finished in {time.time() - t0:.1f}s")

    report = audit.to_dict()
    report["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report["root"] = str(args.root)

    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / "dataset_exploration_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # class table (CSV)
    import csv

    csv_path = args.out / "class_distribution.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["class_id", "class_name", "pixel_count", "pixel_percent",
                         "images_containing", "image_percent"])
        for c in range(NUM_CLASSES):
            writer.writerow([
                c,
                CLASS_ID_TO_NAME[c],
                audit.pixel_counts.get(c, 0),
                f"{audit.class_pixel_share()[c]:.4f}",
                audit.image_presence.get(c, 0),
                f"{audit.class_image_share()[c]:.4f}",
            ])

    # manifest for reproducibility
    from dataset_index import save_manifest, write_manifest_json

    save_manifest(samples, args.out / "dataset_manifest.csv")
    write_manifest_json(samples, args.out / "dataset_manifest.jsonl")

    if not args.no_figures:
        log("Rendering figures ...")
        figs = make_figures(samples, audit, args.figures)
        for f in figs:
            log(f"  figure -> {f}")

    # ---- human readable summary -----------------------------------------
    print()
    print("=" * 78)
    print("NASA AI4Mars - Phase 1 exploration summary")
    print("=" * 78)
    print(f"Root                     : {args.root}")
    print(f"Samples discovered       : {audit.n_samples:,}")
    print(f"Samples with a label     : {audit.n_with_label:,}")
    print(f"Labels missing           : {audit.n_missing_label:,}")
    print(f"Unreadable files         : {audit.n_unreadable:,}")
    print(f"Image/mask size mismatch : {audit.n_size_mismatch:,}")
    print(f"Masks w/ invalid values  : {audit.n_invalid_values:,}")
    print(f"Masks with no annotation : {audit.n_empty_mask:,}")
    print(f"NULL pixels              : {audit.null_pixels:,} "
          f"({report['null_pixel_percent']:.2f}% of all mask pixels)")
    print()
    print(f"{'class':<12}{'pixels':>16}{'% pixels':>12}{'images':>10}{'% images':>11}")
    print("-" * 78)
    for c in range(NUM_CLASSES):
        print(f"{CLASS_ID_TO_NAME[c]:<12}"
              f"{audit.pixel_counts.get(c, 0):>16,}"
              f"{audit.class_pixel_share()[c]:>11.3f}%"
              f"{audit.image_presence.get(c, 0):>10,}"
              f"{audit.class_image_share()[c]:>10.2f}%")
    print("-" * 78)
    print(f"Pixel-level imbalance (max/min)      : {audit.imbalance_ratio():.2f}")
    print(f"Report  : {json_path}")
    print(f"Table   : {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
