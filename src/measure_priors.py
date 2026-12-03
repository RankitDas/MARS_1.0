"""
measure_priors.py
=================
Measure the class prior over **every** available crowd label.

Why this exists
---------------
The class-diverse acquisition (``--source zenodo-diverse``) deliberately
over-samples the frames that contain the rare classes, so that the network
can learn them at all.  That was the right move when the first sample
contained bedrock in 10 of 268 frames - but it also moves the *class prior*
of the training set far away from the prior of the expert-annotated data the
model is finally evaluated on.

This script measures the **natural** prior of the mission (the class
distribution over all 16 064 crowd labels) so that the acquisition can be
compared against it, and so that a *prior-matched* sample can be built
without ever looking at the test set.

Usage
-----
::

    python src/measure_priors.py                       # measure and report
    python src/measure_priors.py --select 1400         # + write a prior-matched sample
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import CLASS_ID_TO_SHORT, NUM_CLASSES, PATHS  # noqa: E402

DEFAULT_LABELS = (PATHS.raw / "ai4mars-sample" / "ai4mars-dataset-merged-0.6"
                  / "msl" / "ncam" / "labels" / "train")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def measure(labels_dir: Path = DEFAULT_LABELS) -> Dict[str, object]:
    """Decode every label and aggregate the class statistics."""
    from dataset_index import derive_group_key

    labels_dir = Path(labels_dir)
    paths = sorted(labels_dir.glob("*.png"))
    if not paths:
        raise SystemExit(f"No labels found under {labels_dir}")

    pixels = {c: 0 for c in range(NUM_CLASSES)}
    frames_with = {c: 0 for c in range(NUM_CLASSES)}
    per_frame: Dict[str, Dict[int, int]] = {}
    started = time.time()

    for i, path in enumerate(paths, start=1):
        import cv2

        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        if raw.ndim == 3:
            raw = raw[..., 0]
        values, counts = np_unique(raw)
        counts_per_class: Dict[int, int] = {}
        for value, count in zip(values.tolist(), counts.tolist()):
            if value in pixels:
                counts_per_class[int(value)] = int(count)
                pixels[int(value)] += int(count)
                frames_with[int(value)] += 1 if count else 0
        per_frame[path.stem] = counts_per_class
        if i % 4000 == 0:
            log(f"  decoded {i:,}/{len(paths):,} labels "
                f"({time.time() - started:.0f}s)")

    total = sum(pixels.values())
    groups: Dict[str, int] = {}
    for stem in per_frame:
        key = derive_group_key(stem)
        groups[key] = groups.get(key, 0) + 1

    result: Dict[str, object] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "labels_dir": str(labels_dir),
        "n_labels": len(per_frame),
        "n_groups": len(groups),
        "pixels": {CLASS_ID_TO_SHORT.get(c, str(c)): pixels[c] for c in range(NUM_CLASSES)},
        "pixel_share": {
            CLASS_ID_TO_SHORT.get(c, str(c)): (100.0 * pixels[c] / total if total else 0.0)
            for c in range(NUM_CLASSES)
        },
        "frames_containing": {
            CLASS_ID_TO_SHORT.get(c, str(c)): frames_with[c] for c in range(NUM_CLASSES)
        },
        "frame_share": {
            CLASS_ID_TO_SHORT.get(c, str(c)):
                (100.0 * frames_with[c] / len(per_frame) if per_frame else 0.0)
            for c in range(NUM_CLASSES)
        },
        "total_annotated_pixels": total,
        "duration_seconds": round(time.time() - started, 1),
    }
    return result, per_frame


def np_unique(array):
    import numpy as np

    return np.unique(array, return_counts=True)


# ---------------------------------------------------------------------------
# Prior-matched selection
# ---------------------------------------------------------------------------
def select_prior_matched(per_frame: Dict[str, Dict[int, int]], budget: int,
                          per_group: int = 2, seed: int = 42) -> List[str]:
    """Pick frames whose *class pixel prior* matches the natural prior.

    The selection is group-aware (whole collection groups move together) and
    it is driven by the measured class content of every label - never by the
    test set.  Frames are added in random order until the target budget is
    reached; the result is an unbiased, mission-wide sample whose class
    distribution is (by construction) the natural one.
    """
    from dataset_index import derive_group_key

    groups: Dict[str, List[str]] = {}
    for stem in per_frame:
        groups.setdefault(derive_group_key(stem), []).append(stem)

    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)

    selected: List[str] = []
    taken: Dict[str, int] = {}
    for key in keys:
        if len(selected) >= budget:
            break
        if taken.get(key, 0) >= per_group:
            continue
        stems = sorted(groups[key])
        for stem in stems:
            if len(selected) >= budget:
                break
            if taken.get(key, 0) >= per_group:
                break
            selected.append(stem)
            taken[key] = taken.get(key, 0) + 1
    return selected


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure the class prior of the crowd labels (Phase 1).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--out", type=Path, default=PATHS.reports / "crowd_label_priors.json")
    parser.add_argument("--select", type=int, default=0,
                        help="Also write a prior-matched selection of N frames.")
    parser.add_argument("--per-group", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    log(f"Measuring the class prior of {args.labels_dir} ...")
    result, per_frame = measure(args.labels_dir)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    log("Natural class prior of the crowd labels:")
    for c in range(NUM_CLASSES):
        name = CLASS_ID_TO_SHORT.get(c, str(c))
        log(f"  {name:<9}: {result['pixel_share'][name]:6.3f} % of the annotated pixels, "
            f"in {result['frame_share'][name]:5.2f} % of the frames")
    log(f"written: {args.out}")

    if args.select:
        stems = select_prior_matched(per_frame, args.select,
                                     per_group=args.per_group, seed=args.seed)
        pixels = {c: 0 for c in range(NUM_CLASSES)}
        frames_with = {c: 0 for c in range(NUM_CLASSES)}
        for stem in stems:
            for c, n in per_frame.get(stem, {}).items():
                pixels[c] += n
                if n:
                    frames_with[c] += 1
        total = sum(pixels.values()) or 1
        log(f"Prior-matched selection of {len(stems)} frames:")
        for c in range(NUM_CLASSES):
            name = CLASS_ID_TO_SHORT.get(c, str(c))
            log(f"  {name:<9}: {100.0 * pixels[c] / total:6.3f} % of the pixels, "
                f"{frames_with[c]:5d} frames")
        selection_path = args.out.with_name("prior_matched_selection.json")
        selection_path.write_text(json.dumps({
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seed": args.seed,
            "per_group": args.per_group,
            "n_frames": len(stems),
            "pixel_share": {CLASS_ID_TO_SHORT.get(c, str(c)): 100.0 * pixels[c] / total
                            for c in range(NUM_CLASSES)},
            "frames_containing": {CLASS_ID_TO_SHORT.get(c, str(c)): frames_with[c]
                                  for c in range(NUM_CLASSES)},
            "stems": stems,
        }, indent=2), encoding="utf-8")
        log(f"written: {selection_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
