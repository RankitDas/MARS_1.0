"""
build_splits.py
===============
Phase 1 - create the reproducible train / validation / test split.

Why this script exists
----------------------
AI4Mars images are **sequential frames** captured while the rover drives.  Two
neighbouring frames overlap by ~80 %.  A naive random split puts such
overlapping frames into different subsets, and the model then appears
brilliantly accurate on the validation set simply because it has already seen
almost the same pixels.  This is *data leakage* and it is the single biggest
trap in this dataset.

The fix used here is **group-aware splitting**:

1. every image is assigned to a *group* (a short drive / time window),
2. groups - not individual images - are shuffled with a fixed seed,
3. whole groups are assigned to train / val / test.

Because a group never crosses a split boundary, train and test images are
always from different drives.

Two split strategies are available:

``random-grouped`` (default)
    The whole dataset (train + expert test) is grouped and split
    80 / 10 / 10.

``official-test``
    The NASA expert-annotated "gold" test set is kept *completely untouched*
    as the test split (this is the scientifically correct choice because it
    matches the original paper), and a validation set is carved out of the
    crowd-sourced training data.

Usage
-----
::

    python src/build_splits.py --root dataset/sample_subset --strategy official-test
    python src/build_splits.py --root dataset/raw/ai4mars-dataset-merged-0.6 \
        --strategy official-test --ratios 0.9 0.1
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import PATHS  # noqa: E402
from dataset_index import Sample, discover  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------
def assign_groups(samples: Sequence[Sample], prefix_len: int) -> Dict[str, str]:
    """Return a mapping ``sample_id -> group key``."""
    from dataset_index import derive_group_key

    groups: Dict[str, str] = {}
    for sample in samples:
        if sample.group:
            groups[sample.sample_id] = sample.group
        else:
            groups[sample.sample_id] = derive_group_key(sample.image_path.name,
                                                         prefix_len=prefix_len)
    return groups


def split_groups(groups: Sequence[str], ratios: Sequence[float],
                 seed: int) -> List[List[str]]:
    """Shuffle the unique groups and cut them into three buckets."""
    unique = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(unique)

    n = len(unique)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    # Guarantee at least one group per split when the dataset allows it.
    if n >= 3:
        n_train = max(1, min(n_train, n - 2))
        n_val = max(1, min(n_val, n - n_train - 1))
    n_test = max(0, n - n_train - n_val)
    return [
        unique[:n_train],
        unique[n_train:n_train + n_val],
        unique[n_train + n_val:n_train + n_val + n_test],
    ]


def class_profile(sample: Sample) -> set:
    """The set of terrain classes that a sample's label actually contains.

    Only the label file is read (the labels are small); a missing or
    unreadable label yields an empty set.
    """
    if not sample.label_path:
        return set()
    path = Path(sample.label_path)
    if not path.exists():
        return set()
    try:
        import cv2
        import numpy as np

        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return set()
        if raw.ndim == 3:
            raw = raw[..., 0]
        values = np.unique(raw)
    except Exception:  # pragma: no cover - defensive
        return set()
    return {int(v) for v in values.tolist() if 0 <= int(v) <= 3}


def group_class_profile(samples: Sequence[Sample], groups: Dict[str, str]) -> Dict[str, set]:
    """Union of the classes present in every frame of a group."""
    profile: Dict[str, set] = {}
    for sample in samples:
        key = groups.get(sample.sample_id)
        if key is None:
            continue
        profile.setdefault(key, set()).update(class_profile(sample))
    return profile


def split_groups_stratified(groups: Sequence[str], ratios: Sequence[float],
                             seed: int,
                             profile: Optional[Dict[str, set]] = None,
                             rare_classes: Sequence[int] = (1, 2, 3)) -> List[List[str]]:
    """Split the groups into train/val/test **stratified by class content**.

    A plain group split can put every frame that contains bedrock, sand or
    big rock into the training half and leave the validation half with
    nothing but soil.  The validation metrics then measure exactly one
    class, and early stopping becomes meaningless.

    This function therefore splits the groups *inside each class stratum*:

    * stratum 0 - groups that contain none of the rare classes (soil only),
    * stratum 1 - groups containing exactly one rare class,
    * stratum 2 - groups containing two rare classes,
    * stratum 3 - groups containing all three rare classes.

    Within a stratum the groups are shuffled with the fixed seed, so the
    result is still completely reproducible - and, because whole groups move
    together, the split stays **leakage free**.
    """
    unique = sorted(set(groups))
    profile = profile or {}
    rng = random.Random(seed)

    strata: Dict[int, List[str]] = {0: [], 1: [], 2: [], 3: []}
    for key in unique:
        classes = profile.get(key, set())
        rarity = sum(1 for c in rare_classes if c in classes)
        strata[min(rarity, 3)].append(key)

    train: List[str] = []
    val: List[str] = []
    test: List[str] = []
    for stratum, keys in strata.items():
        if not keys:
            continue
        rng.shuffle(keys)
        n = len(keys)
        n_train = int(round(ratios[0] * n))
        n_val = int(round(ratios[1] * n))
        if n >= 3:
            n_train = max(1, min(n_train, n - 2))
            n_val = max(1, min(n_val, n - n_train - 1))
        n_test = max(0, n - n_train - n_val)
        train.extend(keys[:n_train])
        val.extend(keys[n_train:n_train + n_val])
        test.extend(keys[n_train + n_val:n_train + n_val + n_test])

    return [train, val, test]


# ---------------------------------------------------------------------------
# Materialisation
# ---------------------------------------------------------------------------
LINK_MODES = ("copy", "hardlink", "symlink", "none")


def materialise(samples: Sequence[Sample], destination: Path, link_mode: str) -> int:
    """Copy / link the image + label of every sample into the split folder."""
    images_dir = destination / "images"
    labels_dir = destination / "labels"
    rover_dir = destination / "rover_masks"
    range_dir = destination / "range_masks"
    for d in (images_dir, labels_dir, rover_dir, range_dir):
        d.mkdir(parents=True, exist_ok=True)

    count = 0
    for sample in samples:
        stem = Path(sample.image_path).stem
        _place(sample.image_path, images_dir / sample.image_path.name, link_mode)
        if sample.label_path:
            _place(sample.label_path, labels_dir / f"{stem}{Path(sample.label_path).suffix}",
                   link_mode)
        if sample.rover_mask_path:
            _place(sample.rover_mask_path, rover_dir / f"{stem}.png", link_mode)
        if sample.range_mask_path:
            _place(sample.range_mask_path, range_dir / f"{stem}.png", link_mode)
        count += 1
    return count


def _place(src: Path, dst: Path, mode: str) -> None:
    """Put ``src`` at ``dst`` using the requested link mode."""
    if not src.exists():
        return
    if dst.exists():
        return
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        try:
            os_link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    elif mode == "symlink":
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)
    else:  # "none" -> manifest only
        return


def os_link(src: Path, dst: Path) -> None:
    import os

    os.link(src, dst)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the leakage-free train/val/test split (Phase 1).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", type=Path, default=PATHS.sample_subset,
                        help="Folder containing the dataset.")
    parser.add_argument("--out", type=Path, default=PATHS.processed,
                        help="Output folder for the split.")
    parser.add_argument("--strategy", choices=["random-grouped", "official-test",
                                              "official-test-stratified"],
                        default="official-test",
                        help="How to assign samples to splits.")
    parser.add_argument("--ratios", type=float, nargs=2, default=[0.9, 0.1],
                        help="Train and validation ratio (test is the remainder).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed - keeps the split reproducible.")
    parser.add_argument("--group-prefix", type=int, default=7,
                        help="Number of leading timestamp characters defining a group. "
                             "7 keeps consecutive frames (which differ by ~6 s) together.")
    parser.add_argument("--link-mode", choices=LINK_MODES, default="hardlink",
                        help="How files are placed into the split folders.")
    parser.add_argument("--clean", action="store_true",
                        help="Delete the output folder before rebuilding.")
    args = parser.parse_args(argv)

    PATHS.ensure()
    if args.clean and args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    log(f"Scanning {args.root} ...")
    samples = discover(args.root, prefix_len=args.group_prefix)
    if not samples:
        log(f"No samples found under {args.root}")
        return 1
    log(f"Found {len(samples):,} samples")

    groups = assign_groups(samples, args.group_prefix)
    unique_groups = sorted(set(groups.values()))
    log(f"Identified {len(unique_groups):,} independent collection groups")

    assignment: Dict[str, str] = {}

    if args.strategy in ("official-test", "official-test-stratified"):
        # Expert-annotated samples -> test.  Crowd-sourced samples -> train/val.
        train_pool = [s for s in samples if not s.split_hint.startswith("test")]
        test_pool = [s for s in samples if s.split_hint.startswith("test")]

        if not test_pool:
            log("No official test samples found - falling back to random-grouped.")
            return _fallback(args, samples, groups)

        pool_groups = [groups[s.sample_id] for s in train_pool]
        if args.strategy == "official-test-stratified":
            profile = group_class_profile(train_pool, groups)
            rare = {k: sorted(v) for k, v in profile.items()}
            log(f"Class profile of {len(rare)} collection groups measured")
            train_g, val_g, _ = split_groups_stratified(
                pool_groups, args.ratios, args.seed, profile=profile)
        else:
            train_g, val_g, _ = split_groups(pool_groups, args.ratios, args.seed)
        train_g_set, val_g_set = set(train_g), set(val_g)
        for s in train_pool:
            g = groups[s.sample_id]
            assignment[s.sample_id] = "train" if g in train_g_set else "val"
        for s in test_pool:
            assignment[s.sample_id] = "test"
    else:
        train_g, val_g, test_g = split_groups(
            [groups[s.sample_id] for s in samples], list(args.ratios) + [1 - sum(args.ratios)],
            args.seed,
        )
        mapping = {"train": set(train_g), "val": set(val_g), "test": set(test_g)}
        for s in samples:
            g = groups[s.sample_id]
            for split_name, gset in mapping.items():
                if g in gset:
                    assignment[s.sample_id] = split_name
                    break

    buckets: Dict[str, List[Sample]] = defaultdict(list)
    for sample in samples:
        split_name = assignment.get(sample.sample_id)
        if split_name:
            buckets[split_name].append(sample)

    log("Split sizes:")
    for name in ("train", "val", "test"):
        log(f"  {name:<6}: {len(buckets.get(name, [])):,} images, "
            f"{len({groups[s.sample_id] for s in buckets.get(name, [])}):,} groups")

    # ---- materialise -----------------------------------------------------
    for name in ("train", "val", "test"):
        if not buckets.get(name):
            continue
        dest = args.out / name
        n = materialise(buckets[name], dest, args.link_mode)
        log(f"  materialised {n:,} files into {dest}")

    # ---- manifests -------------------------------------------------------
    manifest_path = args.out / "split_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sample_id", "split", "group", "image_path",
                         "label_path", "rover_mask_path", "range_mask_path",
                         "split_hint"])
        for sample in samples:
            writer.writerow([
                sample.sample_id,
                assignment.get(sample.sample_id, ""),
                groups[sample.sample_id],
                str(sample.image_path),
                str(sample.label_path or ""),
                str(sample.rover_mask_path or ""),
                str(sample.range_mask_path or ""),
                sample.split_hint,
            ])

    # ---- leakage verification -------------------------------------------
    group_sets = {
        name: {groups[s.sample_id] for s in buckets.get(name, [])}
        for name in ("train", "val", "test")
    }
    overlaps = {}
    names = list(group_sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlaps[f"{a}&{b}"] = sorted(group_sets[a] & group_sets[b])
    leakage_free = all(not v for v in overlaps.values())

    summary = {
        "strategy": args.strategy,
        "seed": args.seed,
        "ratios": {"train": args.ratios[0], "val": args.ratios[1],
                   "test": 1 - sum(args.ratios)},
        "group_prefix_length": args.group_prefix,
        "n_groups": len(unique_groups),
        "n_samples": len(samples),
        "split_sizes": {name: len(buckets.get(name, [])) for name in ("train", "val", "test")},
        "group_overlaps": {k: v for k, v in overlaps.items()},
        "leakage_free": leakage_free,
        "class_composition": _class_composition(buckets),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (args.out / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print()
    print("=" * 70)
    print("Split summary")
    print("=" * 70)
    print(f"Strategy       : {args.strategy}  (seed={args.seed})")
    print(f"Groups         : {len(unique_groups):,}")
    print(f"train / val / test : "
          f"{len(buckets.get('train', [])):,} / {len(buckets.get('val', [])):,} / "
          f"{len(buckets.get('test', [])):,}")
    print(f"Leakage-free   : {leakage_free}")
    for key, value in overlaps.items():
        if value:
            print(f"  !! group overlap {key}: {value[:5]} ...")
    print(f"Manifest       : {manifest_path}")
    return 0


def _class_composition(buckets: Dict[str, List[Sample]]) -> Dict[str, Dict[str, object]]:
    """How many frames of every split contain each terrain class.

    This is the evidence that the validation split is actually able to
    measure something other than "soil": without it, a validation IoU of 0
    for bedrock/sand/big rock is indistinguishable from "the model is bad".
    """
    composition: Dict[str, Dict[str, object]] = {}
    names = ["soil", "bedrock", "sand", "big_rock"]
    for split_name, items in buckets.items():
        counts = {name: 0 for name in names}
        for sample in items:
            for class_id in class_profile(sample):
                counts[names[class_id]] += 1
        composition[split_name] = {
            "frames": len(items),
            "frames_containing_class": counts,
        }
    return composition


def _fallback(args, samples, groups) -> int:
    """Fallback used when no official test split is present."""
    train_g, val_g, test_g = split_groups(
        [groups[s.sample_id] for s in samples], list(args.ratios) + [1 - sum(args.ratios)],
        args.seed,
    )
    mapping = {"train": set(train_g), "val": set(val_g), "test": set(test_g)}
    for name in ("train", "val", "test"):
        bucket = [s for s in samples if groups[s.sample_id] in mapping[name]]
        materialise(bucket, args.out / name, args.link_mode)
    print(f"Fallback split written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
