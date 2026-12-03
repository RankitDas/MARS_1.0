"""
dataset_index.py
================
A *uniform* view over the AI4Mars dataset.

AI4Mars can be obtained in several shapes:

* the official NASA/JPL ZIP (the real v0.6 tree, see ``AI4MARS_V06_LAYOUT``),
* the Hugging Face parquet mirror (flat folders per split), and
* a manually assembled folder of ``images/`` + ``labels/`` pairs.

Rather than teaching every downstream script about all of these shapes, this
module discovers the samples once and returns a list of :class:`Sample`
records with identical fields no matter where the data came from.

Everything downstream (exploration, splitting, training) then works against
this single interface.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from dataset_config import (
    IMAGE_TOKEN,
    PATHS,
    RANGE_TOKEN,
    ROVER_TOKEN,
)


# ---------------------------------------------------------------------------
# The *verified* v0.6 layout of ai4mars-dataset-merged-0.6.zip
# (read from the ZIP central directory over HTTP range requests)
# ---------------------------------------------------------------------------
#: ``key -> (relative folder, role)``.  ``role`` is one of
#: ``images | rover | range | train_labels | test_labels | geo_labels``.
AI4MARS_V06_LAYOUT: Dict[str, Tuple[str, str]] = {
    # -- Curiosity (MSL), navigation camera (greyscale) --------------------
    "msl/ncam/images/edr": "images",
    "msl/ncam/images/mxy": "rover",
    "msl/ncam/images/rng-30m": "range",
    "msl/ncam/labels/train": "train_labels",
    "msl/ncam/labels/test/masked-gold-min1-100agree": "test_labels",
    "msl/ncam/labels/test/masked-gold-min2-100agree": "test_labels",
    "msl/ncam/labels/test/masked-gold-min3-100agree": "test_labels",
    # -- Curiosity (MSL), mast camera (colour) ----------------------------
    "msl/mcam/images": "images",
    "msl/mcam/labels/train": "train_labels",
    # -- Spirit + Opportunity (MER) ----------------------------------------
    "mer/images/eff": "images",
    "mer/images/test": "images",
    "mer/labels/train/merged-unmasked": "train_labels",
    "mer/labels/test/masked-gold-min1-100agree": "test_labels",
    "mer/labels/test/masked-gold-min2-100agree": "test_labels",
    "mer/labels/test/masked-gold-min3-100agree": "test_labels",
    # -- Perseverance (M2020) ----------------------------------------------
    "m2020/images/ncam": "images",
    "m2020/images/mcam": "images",
    "m2020/images/HAFIQ": "images",
    "m2020/labels/NAV": "train_labels",
    "m2020/labels/M2020_GEO/mcam": "geo_labels",
    "m2020/labels/M2020_GEO/ncam": "geo_labels",
}

#: Which label taxonomy lives in which folder.
#: ``NAV`` uses the 4-class traversability taxonomy this project targets;
#: ``M2020_GEO`` uses the 22-class fine-grained geology taxonomy (beta) and is
#: therefore *not* used for training.
NAV_TAXONOMY_FOLDERS = {
    "msl/ncam/labels/train",
    "msl/ncam/labels/test/masked-gold-min1-100agree",
    "msl/ncam/labels/test/masked-gold-min2-100agree",
    "msl/ncam/labels/test/masked-gold-min3-100agree",
    "msl/mcam/labels/train",
    "mer/labels/train/merged-unmasked",
    "mer/labels/test/masked-gold-min1-100agree",
    "mer/labels/test/masked-gold-min2-100agree",
    "mer/labels/test/masked-gold-min3-100agree",
    "m2020/labels/NAV",
}

#: Image folder -> the label folder that belongs to it.
IMAGE_TO_LABEL_FOLDER: Dict[str, str] = {
    "msl/ncam/images/edr": "msl/ncam/labels/train",
    "msl/mcam/images": "msl/mcam/labels/train",
    "mer/images/eff": "mer/labels/train/merged-unmasked",
    "mer/images/test": "mer/labels/test/masked-gold-min1-100agree",
    "m2020/images/ncam": "m2020/labels/NAV",
    "m2020/images/mcam": "m2020/labels/M2020_GEO/mcam",
    "m2020/images/HAFIQ": "m2020/labels/M2020_GEO/ncam",
}

#: Auxiliary mask folders that belong to an image folder.
IMAGE_TO_MASK_FOLDERS: Dict[str, Tuple[str, str]] = {
    "msl/ncam/images/edr": ("msl/ncam/images/mxy", "msl/ncam/images/rng-30m"),
}


# ---------------------------------------------------------------------------
# Sample record
# ---------------------------------------------------------------------------
@dataclass
class Sample:
    """One (image, mask) pair plus optional auxiliary masks."""

    sample_id: str
    image_path: Path
    label_path: Optional[Path] = None
    rover_mask_path: Optional[Path] = None
    range_mask_path: Optional[Path] = None
    split_hint: str = "unknown"
    source: str = "unknown"
    group: str = ""          # grouping key used for leakage-free splitting
    taxonomy: str = "NAV"    # 'NAV' (4 classes) or 'M2020_GEO' (22 classes)
    mission: str = ""        # 'msl' | 'mer' | 'm2020'

    def has_label(self) -> bool:
        return self.label_path is not None and Path(self.label_path).exists()

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        for key in ("image_path", "label_path", "rover_mask_path", "range_mask_path"):
            d[key] = str(d[key]) if d[key] is not None else ""
        return d


# ---------------------------------------------------------------------------
# Grouping key - prevents data leakage between train/val/test
# ---------------------------------------------------------------------------
_DIGIT_RUN = re.compile(r"\d+")


def derive_group_key(filename: str, prefix_len: int = 7) -> str:
    """Derive a "collection group" from an AI4Mars file name.

    AI4Mars images are *sequential frames* captured while the rover drives.
    Two consecutive frames usually overlap heavily.  If such neighbouring
    frames end up in different splits, the validation/test score becomes
    optimistically biased (data leakage).

    The NASA product ids embed the observation timestamp, e.g.::

        NLA_397586928EDR_F0010008AUT_04096M1.JPG   (Curiosity NavCam)
        1n128367857eff0200p1512l0m1.JPG             (Opportunity NavCam)
        ZL0_0011_0667930092_064EBY_...jpg           (Perseverance MastCam)
        VgncRawLeft_0684693433-41490_rectified.jpeg (Perseverance NavCam)

    The **longest run of digits** in each name is the timestamp, so we take
    its first ``prefix_len`` characters.  Frames acquired within the same
    short time window then share a group key, i.e. they come from the same
    drive and must stay on the same side of the split.

    Parameters
    ----------
    filename:
        File name (not the full path).
    prefix_len:
        Number of timestamp characters used as the group key.
    """
    stem = Path(filename).stem
    runs = _DIGIT_RUN.findall(stem)
    if runs:
        longest = max(runs, key=len)
        if len(longest) >= prefix_len:
            return longest[:prefix_len]
        return longest
    return stem[:prefix_len]


# ---------------------------------------------------------------------------
# Label <-> image matching
# ---------------------------------------------------------------------------
def strip_merge_suffix(stem: str) -> str:
    """Remove the ``_merged``, ``_merged6``, ... marker from a label stem."""
    return re.sub(r"_merged\d*$", "", stem)


def build_label_index(label_dir: Path) -> Tuple[Dict[str, Path], Dict[str, List[Path]]]:
    """Index label PNGs of one folder.

    Returns
    -------
    exact:
        ``label stem without _mergedN`` -> path.
    prefixes:
        every underscore-delimited prefix of that stem -> list of paths.
        Used because some releases append extra tokens to the *label* name
        (e.g. MER test labels ``..._16165_T0_merged``).
    """
    exact: Dict[str, Path] = {}
    prefixes: Dict[str, List[Path]] = {}
    if not label_dir.is_dir():
        return exact, prefixes
    for path in sorted(label_dir.glob("*.png")):
        key = strip_merge_suffix(path.stem)
        exact.setdefault(key, path)
        parts = key.split("_")
        for i in range(1, len(parts)):
            prefix = "_".join(parts[:i])
            prefixes.setdefault(prefix, []).append(path)
    return exact, prefixes


def match_label(image_stem: str, exact: Dict[str, Path],
                prefixes: Dict[str, List[Path]]) -> Optional[Path]:
    """Find the label file that belongs to ``image_stem``."""
    if image_stem in exact:
        return exact[image_stem]
    candidates = prefixes.get(image_stem, [])
    if candidates:
        # Prefer the most specific match (shortest extra suffix).
        return min(candidates, key=lambda p: len(p.stem))
    return None


def _token_variant(stem: str, old: str, new: str) -> str:
    """Replace a product token inside a NASA product id (EDR -> MXY / RNG)."""
    return stem.replace(old, new)


# ---------------------------------------------------------------------------
# Layout discovery
# ---------------------------------------------------------------------------
def find_archive_root(root: Path) -> Optional[Path]:
    """Locate the folder that contains the official v0.6 tree."""
    root = Path(root)
    if (root / "msl").is_dir() or (root / "mer").is_dir() or (root / "m2020").is_dir():
        return root
    candidates = [p for p in root.glob("*") if p.is_dir() and
                  ((p / "msl").is_dir() or (p / "mer").is_dir() or (p / "m2020").is_dir())]
    if candidates:
        return candidates[0]
    candidates = [p for p in root.glob("*/*") if p.is_dir() and
                  ((p / "msl").is_dir() or (p / "mer").is_dir() or (p / "m2020").is_dir())]
    if candidates:
        return candidates[0]
    return None


def discover_v06(root: Path, prefix_len: int = 7,
                 taxonomy: str = "NAV") -> List[Sample]:
    """Discover samples inside the official NASA/JPL v0.6 merged release.

    The v0.6 tree (verified against the real ZIP index)::

        <root>/msl/ncam/images/{edr,mxy,rng-30m}/
        <root>/msl/ncam/labels/{train,test/masked-gold-min*}/ 
        <root>/msl/mcam/{images,labels/train}/
        <root>/mer/images/{eff,test}/
        <root>/mer/labels/{train/merged-unmasked,test/masked-gold-min*}/
        <root>/m2020/images/{ncam,mcam,HAFIQ}/
        <root>/m2020/labels/{NAV,M2020_GEO/{ncam,mcam}}/
    """
    base = find_archive_root(root)
    if base is None:
        return []

    samples: List[Sample] = []

    for img_rel in ("msl/ncam/images/edr", "msl/mcam/images", "mer/images/eff",
                    "mer/images/test", "m2020/images/ncam", "m2020/images/mcam",
                    "m2020/images/HAFIQ"):
        img_dir = base / img_rel
        if not img_dir.is_dir():
            continue

        mission = img_rel.split("/")[0]
        label_rel = IMAGE_TO_LABEL_FOLDER.get(img_rel, "")
        label_dir = base / label_rel if label_rel else None

        # The expert "gold" test labels live in a sibling `test/` folder.
        test_label_dir = None
        if "test" not in img_rel:
            candidate = base / Path(label_rel).parent / "test" / "masked-gold-min1-100agree"
            if candidate.is_dir():
                test_label_dir = candidate

        exact, prefixes = build_label_index(label_dir) if label_dir else ({}, {})
        t_exact, t_prefixes = build_label_index(test_label_dir) if test_label_dir else ({}, {})

        rover_dir = range_dir = None
        if img_rel in IMAGE_TO_MASK_FOLDERS:
            rover_rel, range_rel = IMAGE_TO_MASK_FOLDERS[img_rel]
            rover_dir = base / rover_rel
            range_dir = base / range_rel

        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            stem = img_path.stem

            # The expert "gold" test labels take priority: an image that NASA
            # put in the benchmark must be evaluated there, never in training.
            label = match_label(stem, t_exact, t_prefixes)
            split_hint = "test"
            if label is None:
                label = match_label(stem, exact, prefixes)
                split_hint = "train"
            if label is None:
                split_hint = "unlabelled"

            rover = rng = None
            if rover_dir and rover_dir.is_dir():
                cand = rover_dir / f"{_token_variant(stem, IMAGE_TOKEN, ROVER_TOKEN)}.png"
                if cand.exists():
                    rover = cand
                else:
                    cand = rover_dir / f"{stem}.png"
                    if cand.exists():
                        rover = cand
            if range_dir and range_dir.is_dir():
                cand = range_dir / f"{_token_variant(stem, IMAGE_TOKEN, RANGE_TOKEN)}.png"
                if cand.exists():
                    rng = cand
                else:
                    cand = range_dir / f"{stem}.png"
                    if cand.exists():
                        rng = cand

            folder_taxonomy = "NAV"
            if label_rel.startswith("m2020/labels/M2020_GEO"):
                folder_taxonomy = "M2020_GEO"

            samples.append(
                Sample(
                    sample_id=f"{img_rel}/{stem}",
                    image_path=img_path,
                    label_path=label,
                    rover_mask_path=rover,
                    range_mask_path=rng,
                    split_hint=split_hint,
                    source="ai4mars_v06",
                    group=derive_group_key(img_path.name, prefix_len=prefix_len),
                    taxonomy=folder_taxonomy,
                    mission=mission,
                )
            )

    # Restrict to the requested taxonomy (default: the 4-class NAV problem).
    if taxonomy.upper() == "NAV":
        samples = [s for s in samples if s.taxonomy == "NAV"]
    return samples


def discover_flat(
    root: Path,
    prefix_len: int = 7,
    image_dirs: Sequence[str] = ("images", "edr", "image"),
    label_dirs: Sequence[str] = ("labels", "label", "label_mask", "masks"),
) -> List[Sample]:
    """Discover samples in a flat per-split layout.

    Expected layout (each *split* folder is discovered automatically)::

        <root>/<split>/
            images/*.jpg
            labels/*.png
            rover_masks/*.png     (optional)
            range_masks/*.png     (optional)

    This is the layout produced by ``download_dataset.py --source huggingface``
    and by ``build_splits.py``.
    """
    root = Path(root)
    samples: List[Sample] = []
    if not root.is_dir():
        return samples

    split_roots = [p for p in root.iterdir() if p.is_dir()]
    for split_root in sorted(split_roots):
        img_dir = None
        for name in image_dirs:
            if (split_root / name).is_dir():
                img_dir = split_root / name
                break
        if img_dir is None:
            imgs = [p for p in split_root.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            if imgs:
                img_dir = split_root
        if img_dir is None:
            continue

        label_dir = None
        for name in label_dirs:
            if (split_root / name).is_dir():
                label_dir = split_root / name
                break
        rover_dir = split_root / "rover_masks" if (split_root / "rover_masks").is_dir() else None
        range_dir = split_root / "range_masks" if (split_root / "range_masks").is_dir() else None

        exact, prefixes = build_label_index(label_dir) if label_dir else ({}, {})

        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            stem = img_path.stem
            label = match_label(stem, exact, prefixes)
            rover = (rover_dir / img_path.with_suffix(".png").name) if rover_dir else None
            rng = (range_dir / img_path.with_suffix(".png").name) if range_dir else None
            samples.append(
                Sample(
                    sample_id=f"{split_root.name}/{stem}",
                    image_path=img_path,
                    label_path=label,
                    rover_mask_path=rover if rover and rover.exists() else None,
                    range_mask_path=rng if rng and rng.exists() else None,
                    split_hint=split_root.name,
                    source="flat",
                    group=derive_group_key(img_path.name, prefix_len=prefix_len),
                    taxonomy="NAV",
                    mission="flat",
                )
            )
    return samples


def discover(root: Path = PATHS.raw, prefix_len: int = 7,
            taxonomy: str = "NAV") -> List[Sample]:
    """Auto-detect the layout below ``root`` and return the sample list."""
    root = Path(root)
    if not root.is_dir():
        return []
    v06 = discover_v06(root, prefix_len=prefix_len, taxonomy=taxonomy)
    if v06:
        return v06
    flat = discover_flat(root, prefix_len=prefix_len)
    if flat:
        return flat
    for child in sorted(root.iterdir()):
        if child.is_dir():
            nested = discover(child, prefix_len=prefix_len, taxonomy=taxonomy)
            if nested:
                return nested
    return []


# ---------------------------------------------------------------------------
# Manifest persistence (reproducibility)
# ---------------------------------------------------------------------------
MANIFEST_COLUMNS = [
    "sample_id",
    "image_path",
    "label_path",
    "rover_mask_path",
    "range_mask_path",
    "split_hint",
    "source",
    "group",
    "taxonomy",
    "mission",
]


def save_manifest(samples: Sequence[Sample], path: Path) -> Path:
    """Write the sample list to a CSV manifest (the reproducible 'index')."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for sample in samples:
            writer.writerow(sample.to_dict())
    return path


def load_manifest(path: Path) -> List[Sample]:
    """Read a manifest CSV back into :class:`Sample` objects."""
    path = Path(path)
    samples: List[Sample] = []
    with open(path, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            def _p(key: str) -> Optional[Path]:
                value = row.get(key, "")
                return Path(value) if value else None

            samples.append(
                Sample(
                    sample_id=row["sample_id"],
                    image_path=Path(row["image_path"]),
                    label_path=_p("label_path"),
                    rover_mask_path=_p("rover_mask_path"),
                    range_mask_path=_p("range_mask_path"),
                    split_hint=row.get("split_hint", "unknown"),
                    source=row.get("source", "unknown"),
                    group=row.get("group", ""),
                    taxonomy=row.get("taxonomy", "NAV"),
                    mission=row.get("mission", ""),
                )
            )
    return samples


def write_manifest_json(samples: Sequence[Sample], path: Path) -> Path:
    """Write a JSON-lines manifest (handy for notebooks / debugging)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_dict()) + "\n")
    return path


if __name__ == "__main__":  # pragma: no cover
    root = Path(os.environ.get("AI4MARS_ROOT", PATHS.raw))
    found = discover(root)
    print(f"Found {len(found)} samples below {root}")
    if found:
        print(f"Example: {found[0]}")
