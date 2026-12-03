"""
download_dataset.py
===================
Phase 1 - dataset acquisition for NASA AI4Mars.

Three acquisition routes are supported:

``zenodo``
    Downloads the **official** NASA/JPL merged release
    (``ai4mars-dataset-merged-0.6.zip``, 16.2 GB) from Zenodo with resume
    support and MD5 verification, then extracts it.
    *This is the citable, canonical source - use it for the final report.*

``zenodo-sample``
    Uses HTTP Range requests to pull **only** a few thousand files out of the
    16.2 GB archive (a few hundred MB of traffic).  Ideal for a first look,
    for laptops on metered connections, and for CI smoke-tests.

``huggingface``
    Downloads the Hugging Face parquet mirror
    (``hassanjbara/AI4MARS``) and materialises it into the same flat folder
    layout.  ~6.5 GB for the whole dataset, and individual shards can be
    downloaded on their own.

Examples
--------
::

    # 1. quick look at real NASA data (minutes, small download)
    python src/download_dataset.py --source zenodo-sample --max-images 200

    # 2. full official dataset (long download, ~16 GB)
    python src/download_dataset.py --source zenodo

    # 3. parquet mirror, only the first 500 train images
    python src/download_dataset.py --source huggingface --train-samples 500
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Make the module runnable as `python src/download_dataset.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import (  # noqa: E402
    HUGGINGFACE_REPO,
    KAGGLE_URL,
    PATHS,
    ZENODO_FILES,
    ZENODO_RECORD_URL,
)

PATHS.ensure()

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:,.1f} {unit}"
        n /= 1024.0
    return f"{n:,.1f} PB"


def md5_of_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    """Compute the MD5 checksum of a local file (used to verify downloads)."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def log(message: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


# ---------------------------------------------------------------------------
# Route 1 & 2 - Zenodo (full download / range-based sampling)
# ---------------------------------------------------------------------------
def download_zenodo_full(which: str = "merged", verify: bool = True,
                         extract: bool = True, force: bool = False) -> Path:
    """Download and extract the full official Zenodo archive."""
    import requests

    meta = ZENODO_FILES[which]
    url = str(meta["url"])
    target = PATHS.raw / str(meta["name"])
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not force:
        log(f"{target.name} already present - skipping download (use --force to redo)")
    else:
        expected_size = int(meta["size_bytes"])
        part = target.with_suffix(target.suffix + ".part")
        log(f"Downloading {meta['name']} ({human_bytes(expected_size)}) -> {target}")
        log(f"Source: {url}")

        headers = {"User-Agent": "mars-terrain-segmentation/phase1"}
        mode = "wb"
        downloaded = 0
        if part.exists():
            downloaded = part.stat().st_size
            mode = "ab"
            log(f"Resuming from {human_bytes(downloaded)}")

        with requests.get(url, headers=headers, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length", expected_size)) + downloaded
            last_report = time.time()
            with open(part, mode) as fh:
                for block in resp.iter_content(chunk_size=4 * 1024 * 1024):
                    if not block:
                        continue
                    fh.write(block)
                    downloaded += len(block)
                    if time.time() - last_report > 5:
                        pct = 100.0 * downloaded / max(total, 1)
                        log(f"  {human_bytes(downloaded)} / {human_bytes(total)} ({pct:5.1f}%)")
                        last_report = time.time()
        part.replace(target)
        log(f"Download finished: {target}")

    if verify:
        expected_md5 = str(meta["md5"])
        log(f"Verifying MD5 (this reads the whole file, be patient)...")
        actual = md5_of_file(target)
        if actual != expected_md5:
            log(f"MD5 MISMATCH: expected {expected_md5}, got {actual}")
            log("The file is corrupt - delete it and re-run with --force.")
            raise SystemExit(2)
        log(f"MD5 OK: {actual}")

    if extract:
        extract_dir = PATHS.raw / target.stem
        log(f"Extracting to {extract_dir}")
        extract_zip(target, extract_dir)
    return target


def extract_zip(archive: Path, destination: Path) -> Path:
    """Extract a local ZIP archive (shutil-based, keeps the folder tree)."""
    import zipfile

    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
        total = len(members)
        for i, info in enumerate(members, start=1):
            zf.extract(info, destination)
            if i % 5000 == 0 or i == total:
                log(f"  extracted {i:,}/{total:,} members")
    return destination


def download_zenodo_sample(max_train: int = 200, max_test: int = 322,
                           include_masks: bool = True,
                           include_docs: bool = True) -> Path:
    """Pull a small, *real* subset straight out of the official 16.2 GB ZIP.

    Only the ZIP central directory plus the requested members are transferred
    (~30 MB for the index + the selected files).  Crucially the original NASA
    product ids are preserved, so the leakage-free group split works on this
    subset exactly as it does on the full dataset.
    """
    from archive_utils import extract_remote_zip, list_remote_zip, summarise_tree
    from dataset_config import ZENODO_DOC_FILES
    from dataset_index import derive_group_key

    url = str(ZENODO_FILES["merged"]["content_url"])
    log(f"Reading the remote ZIP index of {ZENODO_FILES['merged']['name']} ...")
    entries = list_remote_zip(url, chunk_size=8 * 1024 * 1024)
    log("Archive structure:")
    print(summarise_tree(entries, max_depth=3))

    by_folder: Dict[str, List[str]] = {}
    for entry in entries:
        if entry.is_dir:
            continue
        folder = "/".join(Path(entry.name).parts[1:-1])  # strip archive root + file
        by_folder.setdefault(folder, []).append(entry.name)

    def pick(folder: str, suffix: str) -> List[str]:
        return sorted(n for n in by_folder.get(folder, [])
                      if n.lower().endswith(suffix.lower()))

    edr = pick("msl/ncam/images/edr", ".jpg")
    train_labels = pick("msl/ncam/labels/train", ".png")
    gold_labels = pick("msl/ncam/labels/test/masked-gold-min1-100agree", ".png")
    mxy = pick("msl/ncam/images/mxy", ".png")
    rng = pick("msl/ncam/images/rng-30m", ".png")

    log(f"msl/ncam: {len(edr):,} EDR images, {len(train_labels):,} train labels, "
        f"{len(gold_labels):,} expert (gold) test labels")

    label_index = {Path(n).stem: n for n in train_labels}
    gold_index = {Path(n).stem.replace("_merged", ""): n for n in gold_labels}
    mxy_index = {Path(n).stem: n for n in mxy}
    rng_index = {Path(n).stem: n for n in rng}

    wanted: List[str] = []
    # --- expert test set first (it is the scientifically relevant split) ---
    test_ids = list(gold_index.keys())
    for base in test_ids[:max_test]:
        wanted.append(gold_index[base])
        img_name = base + ".JPG"
        for candidate in edr:
            if Path(candidate).stem == base:
                wanted.append(candidate)
                break
    # --- a training sample -------------------------------------------------
    # Frames are selected *per collection group* (drive), taking at most
    # `per_group` consecutive frames from each drive.  This keeps genuine
    # neighbouring frames in the sample - which is exactly what the
    # leakage-free split has to protect against - while still spanning many
    # different drives instead of only the first few minutes of the mission.
    per_group = 2
    groups: Dict[str, List[str]] = {}
    for img in edr:
        base = Path(img).stem
        if base not in label_index:
            continue
        key = derive_group_key(Path(img).name)
        groups.setdefault(key, []).append(img)

    taken = 0
    for key in sorted(groups):
        if taken >= max_train:
            break
        for img in groups[key][:per_group]:
            if taken >= max_train:
                break
            base = Path(img).stem
            wanted.append(img)
            wanted.append(label_index[base])
            if include_masks:
                mxy_name = base.replace("EDR", "MXY")
                rng_name = base.replace("EDR", "RNG")
                if mxy_name in mxy_index:
                    wanted.append(mxy_index[mxy_name])
                if rng_name in rng_index:
                    wanted.append(rng_index[rng_name])
            taken += 1

    if include_docs:
        wanted.extend(ZENODO_DOC_FILES)

    destination = PATHS.raw / "ai4mars-sample"
    destination.mkdir(parents=True, exist_ok=True)
    log(f"Extracting {len(wanted):,} members to {destination}")
    extract_remote_zip(url, wanted, destination, verbose=False)
    log(f"Done. Sample available at {destination}")
    return destination


# ---------------------------------------------------------------------------
# Route 3 - Hugging Face parquet mirror
# ---------------------------------------------------------------------------
HF_SPLIT_TO_FILES = {
    "train": ["data/train-00000-of-00013.parquet"],
    "test_min1": ["data/test_min1-00000-of-00001.parquet"],
    "test_min2": ["data/test_min2-00000-of-00001.parquet"],
    "test_min3": ["data/test_min3-00000-of-00001.parquet"],
}


def _load_or_fetch_index(url: str) -> List:
    """Read the remote ZIP index, using the cached copy when possible.

    The central directory of the 16.2 GB archive costs 34 MB and ~90 s to
    read; the result never changes, so it is cached in
    ``outputs/reports/ai4mars_archive_index_v0.6.json``.
    """
    import json

    from archive_utils import list_remote_zip, summarise_tree

    cache = PATHS.reports / "ai4mars_archive_index_v0.6.json"
    if cache.exists():
        try:
            raw = json.loads(cache.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw:
                from archive_utils import ZipEntry

                entries = [
                    ZipEntry(name=e["name"], size=e.get("size", 0),
                             compressed_size=e.get("compressed_size", 0))
                    for e in raw
                ]
                log(f"Using the cached archive index ({len(entries):,} entries) "
                    f"from {cache.name}")
                return entries
        except Exception:  # pragma: no cover - fall back to the network
            pass

    log("Reading the remote ZIP index ...")
    entries = list_remote_zip(url, chunk_size=8 * 1024 * 1024)
    print(summarise_tree(entries, max_depth=3))
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([e.__dict__ for e in entries], indent=1),
                         encoding="utf-8")
        log(f"Cached the archive index in {cache}")
    except Exception:  # pragma: no cover
        pass
    return entries


def _label_class_counts(path: Path) -> Dict[int, int]:
    """Count the class ids inside a label PNG (255 = NULL is counted as well)."""
    import cv2
    import numpy as np

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return {}
    if raw.ndim == 3:
        raw = raw[..., 0]
    values, counts = np.unique(raw, return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts)}


def download_zenodo_diverse(max_train: int = 1400, max_test: int = 322,
                             per_group: int = 2, include_masks: bool = True,
                             include_docs: bool = True,
                             destination: Optional[Path] = None,
                             selection_file: Optional[Path] = None) -> Path:
    """Pull a **class-diverse** training sample straight out of the archive.

    Why this route exists
    ---------------------
    The cheap ``zenodo-sample`` route takes the *first* frames of the archive.
    Those frames come from the first drives of the mission, where the terrain
    happens to be almost entirely soil: in the 268-frame sample only **10**
    frames contained bedrock, **22** contained sand and **23** contained big
    rock.  A model trained on that cannot learn the three interesting classes
    - it simply learns "soil everywhere", which is exactly what the first
    training run did (bedrock/sand IoU = 0).

    The fix is to let the **labels** decide which frames are worth
    downloading.  The MSL NavCam crowd labels are tiny (6 kB each, 103 MB for
    all 16,065 frames) while the images are large (337 kB each, 6 GB in
    total).  So this route:

    1. downloads **all** crowd labels (and the auxiliary masks),
    2. measures the class content of every label locally,
    3. selects a group-aware, class-diverse subset of frames,
    4. downloads only the images of those frames.

    The result is a training set in which the rare classes are actually
    represented, at the cost of a few hundred megabytes of traffic.

    ``selection_file``
        An optional JSON file with a ``stems`` list (as written by
        ``src/measure_priors.py``).  When it is given, the frame selection
        is taken from that file instead of the rarity buckets - this is how
        a **prior-matched** sample is fetched.
    """
    from archive_utils import extract_members, summarise_tree
    from dataset_config import ZENODO_DOC_FILES
    from dataset_index import derive_group_key

    url = str(ZENODO_FILES["merged"]["content_url"])
    entries = _load_or_fetch_index(url)
    print(summarise_tree(entries, max_depth=3))

    by_folder: Dict[str, List[str]] = {}
    for entry in entries:
        if entry.is_dir:
            continue
        folder = "/".join(Path(entry.name).parts[1:-1])
        by_folder.setdefault(folder, []).append(entry.name)

    def pick(folder: str, suffix: str) -> List[str]:
        return sorted(n for n in by_folder.get(folder, [])
                      if n.lower().endswith(suffix.lower()))

    edr = pick("msl/ncam/images/edr", ".jpg")
    train_labels = pick("msl/ncam/labels/train", ".png")
    gold_labels = pick("msl/ncam/labels/test/masked-gold-min1-100agree", ".png")
    mxy = pick("msl/ncam/images/mxy", ".png")
    rng = pick("msl/ncam/images/rng-30m", ".png")

    label_index = {Path(n).stem: n for n in train_labels}
    gold_index = {Path(n).stem.replace("_merged", ""): n for n in gold_labels}
    mxy_index = {Path(n).stem: n for n in mxy}
    rng_index = {Path(n).stem: n for n in rng}

    log(f"msl/ncam: {len(edr):,} EDR images, {len(train_labels):,} train labels, "
        f"{len(gold_labels):,} expert (gold) test labels")

    destination = Path(destination or (PATHS.raw / "ai4mars-sample"))
    destination.mkdir(parents=True, exist_ok=True)

    # ---- 1. every label (+ the expert test set + the docs) ---------------
    wanted: List[str] = list(train_labels)
    wanted.extend(gold_labels)
    if include_masks:
        wanted.extend(mxy)
        wanted.extend(rng)
    if include_docs:
        wanted.extend(ZENODO_DOC_FILES)
    log(f"Fetching {len(wanted):,} label/mask/doc members (the cheap files) ...")
    extract_members(url, wanted, destination, verbose=True, progress_every=2000)

    # ---- 2. measure every crowd label ------------------------------------
    log("Measuring the class content of every crowd label ...")
    frame_stats: Dict[str, Dict[int, int]] = {}
    for stem, member in label_index.items():
        local = destination / Path(member)
        if not local.exists():
            continue
        counts = _label_class_counts(local)
        if not counts:
            continue
        frame_stats[stem] = counts
    log(f"  {len(frame_stats):,} labels decoded")

    # ---- 3. group the frames and score them ------------------------------
    groups: Dict[str, List[str]] = {}
    groups_of_stem: Dict[str, str] = {}
    for stem in frame_stats:
        key = derive_group_key(stem)
        groups.setdefault(key, []).append(stem)
        groups_of_stem[stem] = key
    log(f"  {len(groups):,} independent collection groups")

    def rarity(counts: Dict[int, int]) -> int:
        """How many of the three non-soil classes the frame contains."""
        return sum(1 for c in (1, 2, 3) if counts.get(c, 0) > 0)

    # Groups are bucketed by their rarest content, then the groups inside a
    # bucket are spread over the whole mission (stride) so that the sample is
    # not concentrated in a few sols.
    buckets: Dict[int, List[str]] = {0: [], 1: [], 2: [], 3: []}
    for key, stems in groups.items():
        best = max(rarity(frame_stats[s]) for s in stems)
        buckets[min(best, 3)].append(key)

    selected_stems: List[str] = []
    selected_groups: set = set()
    per_group_taken: Dict[str, int] = {}

    def take_from_group(key: str, budget: int) -> None:
        stems = groups[key]
        # Inside a group prefer the frames with the rarest content.
        stems = sorted(stems, key=lambda s: (-rarity(frame_stats[s]), s))
        for stem in stems:
            if budget <= 0 or per_group_taken.get(key, 0) >= per_group:
                break
            selected_stems.append(stem)
            per_group_taken[key] = per_group_taken.get(key, 0) + 1
            budget -= 1

    budget = max_train
    if selection_file is not None:
        # A pre-computed (e.g. prior-matched) selection replaces the buckets.
        import json as _json

        wanted_stems = _json.loads(Path(selection_file).read_text(encoding="utf-8"))
        if isinstance(wanted_stems, dict):
            wanted_stems = wanted_stems.get("stems", [])
        selected_stems = [s for s in wanted_stems if s in frame_stats]
        # The groups of a pre-computed selection are whatever groups its
        # frames belong to - they are not known in advance.
        selected_groups = {groups_of_stem.get(s, s) for s in selected_stems}
        log(f"Using the pre-computed selection {selection_file} "
            f"({len(selected_stems):,} of {len(wanted_stems):,} frames available)")
    else:
        for bucket_id in (3, 2, 1, 0):
            keys = sorted(buckets[bucket_id])
            if not keys:
                continue
            # Spread the groups over the mission instead of taking a contiguous run.
            stride = max(1, len(keys) // max(1, max_train // max(1, per_group * 4)))
            ordered = keys[::stride] if stride > 1 else keys
            for key in ordered:
                if budget <= 0:
                    break
                if key in selected_groups:
                    continue
                selected_groups.add(key)
                take_from_group(key, budget)
                budget = max(0, budget - per_group_taken.get(key, 0))
            log(f"  bucket {bucket_id} (rarity {bucket_id}): "
                f"{len(selected_stems):,} frames selected so far")

    # ---- 4. fetch the images of the selected frames -----------------------
    image_members: List[str] = []
    for stem in selected_stems:
        img_name = stem + ".JPG"
        for candidate in edr:
            if Path(candidate).stem == stem:
                image_members.append(candidate)
                break
    log(f"Fetching {len(image_members):,} EDR images for the selected frames ...")
    extract_members(url, image_members, destination, verbose=True, progress_every=200)

    # ---- 5. summary -------------------------------------------------------
    counts = {c: 0 for c in range(4)}
    frames_with = {c: 0 for c in range(4)}
    for stem in selected_stems:
        for c in range(4):
            n = frame_stats.get(stem, {}).get(c, 0)
            counts[c] += n
            if n:
                frames_with[c] += 1
    total = sum(counts.values()) or 1
    log("Selected training sample:")
    for c, name in enumerate(["soil", "bedrock", "sand", "big rock"]):
        log(f"  {name:<9}: {counts[c]:>14,} pixels ({100 * counts[c] / total:5.2f} %), "
            f"{frames_with[c]:>5,} frames")
    log(f"  groups   : {len(selected_groups):,}")
    log(f"Done. Sample available at {destination}")
    return destination


def download_huggingface(train_samples: int = 0, test_samples: int = 0,
                         include_masks: bool = True,
                         out_root: Optional[Path] = None) -> Path:
    """Materialise a subset of the Hugging Face parquet mirror as image files."""
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependency. Run: pip install huggingface_hub pyarrow pillow\n"
            f"(original error: {exc})"
        )

    out_root = Path(out_root or PATHS.sample_subset)
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = PATHS.raw / "hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    plan: List[Tuple[str, str, int]] = []
    if train_samples > 0:
        plan.append(("train", HF_SPLIT_TO_FILES["train"][0], train_samples))
    if test_samples > 0:
        plan.append(("test_min1", HF_SPLIT_TO_FILES["test_min1"][0], test_samples))

    for split, filename, limit in plan:
        log(f"Fetching {filename} from Hugging Face ({HUGGINGFACE_REPO})")
        local = hf_hub_download(
            repo_id=HUGGINGFACE_REPO,
            filename=filename,
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
        _materialise_parquet(
            parquet_path=Path(local),
            out_root=out_root,
            split=split,
            limit=limit,
            include_masks=include_masks,
        )
    log(f"Materialised subset at {out_root}")
    return out_root


def _materialise_parquet(parquet_path: Path, out_root: Path, split: str,
                         limit: int, include_masks: bool = True) -> None:
    """Write parquet rows to ``<out_root>/<split>/{images,labels,...}``."""
    import pyarrow.parquet as pq
    from PIL import Image

    split_dir = out_root / split
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    rover_dir = split_dir / "rover_masks"
    range_dir = split_dir / "range_masks"
    for d in (images_dir, labels_dir, rover_dir, range_dir):
        d.mkdir(parents=True, exist_ok=True)

    parquet_file = pq.ParquetFile(parquet_path)
    written = 0
    log(f"  reading {parquet_path.name} -> {split_dir}")

    def _save(struct_value, target: Path) -> bool:
        if struct_value is None:
            return False
        data = struct_value.get("bytes") if isinstance(struct_value, dict) else None
        if not data:
            return False
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception:
            return False
        if target.suffix.lower() in {".jpg", ".jpeg"} and img.mode not in {"RGB", "L"}:
            img = img.convert("RGB")
        img.save(target)
        return True

    for batch in parquet_file.iter_batches(batch_size=64):
        rows = batch.to_pylist()
        for row in rows:
            if written >= limit:
                break
            idx = written
            stem = f"{split}_{idx:06d}"
            img_path = images_dir / f"{stem}.jpg"
            if not _save(row.get("image"), img_path):
                continue
            lbl_path = labels_dir / f"{stem}.png"
            if not _save(row.get("label_mask"), lbl_path):
                lbl_path.unlink(missing_ok=True)
                img_path.unlink(missing_ok=True)
                continue
            if include_masks:
                _save(row.get("rover_mask"), rover_dir / f"{stem}.png")
                _save(row.get("range_mask"), range_dir / f"{stem}.png")
            written += 1
            if written % 200 == 0:
                log(f"    {written:,} samples written")
        if written >= limit:
            break
    log(f"  {split}: {written:,} samples written to {split_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def print_instructions() -> None:
    print(
        """
NASA AI4Mars - manual download instructions
===========================================

OFFICIAL (recommended, citable)
-------------------------------
1. Open  https://zenodo.org/records/15995036
2. Download `ai4mars-dataset-merged-0.6.zip`  (16.2 GB)
   expected MD5: daf80a86021253292e6c425f97baa5c6
3. Extract into  dataset/raw/   so that you end up with
   dataset/raw/ai4mars-dataset-merged-0.6/msl/images/edr/...
4. Run:  python src/download_dataset.py --source zenodo --verify
   (if the archive is already in dataset/raw it will only verify + extract)

OR simply run:  python src/download_dataset.py --source zenodo

LIGHT-WEIGHT PARQUET MIRROR
---------------------------
1. Open  https://huggingface.co/datasets/hassanjbara/AI4MARS
2. Download individual parquet shards from the `data/` folder, or run
   python src/download_dataset.py --source huggingface --train-samples 500

KAGGLE MIRROR (requires a Kaggle account + API token)
------------------------------------------------------
1. https://www.kaggle.com/datasets/yash92328/ai4mars-terrainaware-autonomous-driving-on-mars
2. `kaggle datasets download -d yash92328/ai4mars-terrainaware-autonomous-driving-on-mars -p dataset/raw --unzip`

ALL SOURCES ARE PUBLIC AND CC-BY-4.0 / CC0. Please cite:
  Swan, R. M. et al., "AI4MARS: A Dataset for Terrain-Aware Autonomous Driving
  on Mars", CVPR Workshops 2021.  DOI: 10.1109/CVPRW53098.2021.00226
"""
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download / prepare the NASA AI4Mars dataset (Phase 1).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",
        choices=["zenodo", "zenodo-sample", "zenodo-diverse", "huggingface", "instructions"],
        default="instructions",
        help="Which acquisition route to use.",
    )
    parser.add_argument("--which", choices=["merged", "unmerged"], default="merged",
                        help="Which Zenodo archive to download.")
    parser.add_argument("--max-images", type=int, default=200,
                        help="Number of training images for --source zenodo-sample.")
    parser.add_argument("--max-test", type=int, default=322,
                        help="Number of expert test images for --source zenodo-sample.")
    parser.add_argument("--per-group", type=int, default=2,
                        help="Maximum number of frames taken from one collection "
                             "group (--source zenodo-diverse).")
    parser.add_argument("--selection-file", type=Path, default=None,
                        help="A JSON file with a 'stems' list that replaces the "
                             "rarity-bucket selection (--source zenodo-diverse). "
                             "Use it with the prior-matched selection written by "
                             "src/measure_priors.py.")
    parser.add_argument("--train-samples", type=int, default=0,
                        help="Number of training images for --source huggingface.")
    parser.add_argument("--test-samples", type=int, default=0,
                        help="Number of test images for --source huggingface.")
    parser.add_argument("--no-masks", action="store_true",
                        help="Skip rover/range masks when materialising parquet.")
    parser.add_argument("--verify", action="store_true", default=True,
                        help="Verify the MD5 checksum after a full download.")
    parser.add_argument("--force", action="store_true",
                        help="Re-download even if the archive already exists.")
    args = parser.parse_args(argv)

    PATHS.ensure()

    if args.source == "instructions":
        print_instructions()
        return 0
    if args.source == "zenodo":
        download_zenodo_full(which=args.which, verify=args.verify,
                             force=args.force)
        return 0
    if args.source == "zenodo-sample":
        download_zenodo_sample(max_train=args.max_images, max_test=args.max_test)
        return 0
    if args.source == "zenodo-diverse":
        download_zenodo_diverse(max_train=args.max_images, max_test=args.max_test,
                                per_group=args.per_group,
                                selection_file=args.selection_file)
        return 0
    if args.source == "huggingface":
        download_huggingface(train_samples=args.train_samples,
                             test_samples=args.test_samples,
                             include_masks=not args.no_masks)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
