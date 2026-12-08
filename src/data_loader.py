"""
data_loader.py
==============
Phase 2 - the TensorFlow input pipeline for NASA AI4Mars.

This module wires :mod:`src.preprocessing` into TensorFlow.  It deliberately
contains **no preprocessing logic of its own** - every transform is delegated
to the functions in ``preprocessing.py`` so that the notebook, the trainer,
the evaluator and the web app can never disagree.

Two entry points are provided:

``AI4MarsSequence``
    A :class:`tf.keras.utils.Sequence`.  Simple, transparent, works with
    ``model.fit()`` out of the box, and easy to explain in a report.

``build_tf_dataset``
    A ``tf.data.Dataset`` built with ``from_generator`` around the same
    Python generator.  This gives TensorFlow's prefetching and parallel
    calling, which is noticeably faster on a real training run.

Both read the *same* split manifest produced by ``src/build_splits.py``, so
the leakage-free split is respected by construction.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import IGNORE_INDEX, NUM_CLASSES, PATHS  # noqa: E402
from preprocessing import (  # noqa: E402
    PairedAugmenter,
    PreprocessConfig,
    PreprocessedSample,
    normalize_image,
    prepare_arrays,
    preprocess_pair,
)


# ---------------------------------------------------------------------------
# Split manifest
# ---------------------------------------------------------------------------
@dataclass
class SampleRecord:
    """One row of ``dataset/processed/split_manifest.csv``."""

    sample_id: str
    split: str
    group: str
    image_path: Path
    label_path: Optional[Path]
    rover_mask_path: Optional[Path] = None
    range_mask_path: Optional[Path] = None

    def __post_init__(self) -> None:
        self.image_path = Path(self.image_path)
        if self.label_path is not None:
            self.label_path = Path(self.label_path)
        if self.rover_mask_path:
            self.rover_mask_path = Path(self.rover_mask_path)
        if self.range_mask_path:
            self.range_mask_path = Path(self.range_mask_path)


def load_split_records(
    processed_dir: Path = PATHS.processed,
    splits: Sequence[str] = ("train", "val", "test"),
) -> Dict[str, List[SampleRecord]]:
    """Read the leakage-free split manifest written by ``build_splits.py``.

    Returns
    -------
    dict
        ``{"train": [SampleRecord, ...], "val": [...], "test": [...]}``
    """
    manifest = Path(processed_dir) / "split_manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(
            f"Split manifest not found: {manifest}\n"
            "Run:  python src/build_splits.py --root dataset/raw/ai4mars-sample "
            "--strategy official-test --seed 42"
        )

    wanted = set(splits)
    records: Dict[str, List[SampleRecord]] = {name: [] for name in wanted}
    with open(manifest, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            split = row.get("split", "")
            if split not in wanted:
                continue
            label = row.get("label_path") or ""
            rover = row.get("rover_mask_path") or ""
            range_mask = row.get("range_mask_path") or ""
            records[split].append(
                SampleRecord(
                    sample_id=row["sample_id"],
                    split=split,
                    group=row.get("group", ""),
                    image_path=row["image_path"],
                    label_path=label if label else None,
                    rover_mask_path=rover if rover else None,
                    range_mask_path=range_mask if range_mask else None,
                )
            )
    for name in records:
        records[name].sort(key=lambda r: r.sample_id)
    return records


# ---------------------------------------------------------------------------
# In-memory cache
# ---------------------------------------------------------------------------
def preload_records(records: Sequence[SampleRecord],
                    config: Optional[PreprocessConfig] = None,
                    verbose: bool = True) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Decode and resize a whole split into RAM.

    Decoding a 1024x1024 JPEG costs far more time than the network needs for
    one step, so the frames are decoded **once** and kept at the working
    resolution.  The augmentation is then applied to the small arrays - which
    is mathematically the same operation as augmenting first and resizing
    afterwards, only much cheaper.

    Memory cost per frame at 128x128: ~49 kB (image) + 16 kB (mask), i.e.
    ~92 MB for 1400 frames.
    """
    from preprocessing import (
        apply_auxiliary_masks,
        apply_enhancement,
        encode_mask,
        load_binary_mask,
        load_image,
        load_mask,
        resize_image,
        resize_mask,
    )

    config = config or PreprocessConfig()
    cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    started = time.time()
    for i, record in enumerate(records):
        if record.label_path is None:
            continue
        try:
            image = load_image(record.image_path)
            mask = encode_mask(load_mask(record.label_path))
            if config.apply_auxiliary_masks:
                rover = load_binary_mask(record.rover_mask_path) \
                    if record.rover_mask_path else None
                range_mask = load_binary_mask(record.range_mask_path) \
                    if record.range_mask_path else None
                mask = apply_auxiliary_masks(mask, rover, range_mask)
            # The enhancement runs at the native resolution, exactly like in
            # ``prepare_pair`` - a dataset whose frames are already enhanced
            # on disk is left alone.
            if not config.enhancement_preapplied:
                image = apply_enhancement(image, config)
            image = resize_image(image, config.image_size)
            mask = resize_mask(mask, config.image_size)
            cache[record.sample_id] = (image, mask)
        except Exception as exc:  # pragma: no cover - corrupt file guard
            print(f"[data_loader] skipping {record.sample_id}: {exc}")
            continue
        if verbose and (i + 1) % 200 == 0:
            print(f"[data_loader] cached {i + 1}/{len(records)} frames",
                  flush=True)
    if verbose:
        megabytes = sum(img.nbytes + msk.nbytes
                        for img, msk in cache.values()) / 1e6
        print(f"[data_loader] {len(cache)} frames cached in RAM "
              f"({megabytes:.1f} MB, {time.time() - started:.1f} s)", flush=True)
    return cache


# ---------------------------------------------------------------------------
# The generator
# ---------------------------------------------------------------------------
def _iter_samples(
    records: Sequence[SampleRecord],
    config: PreprocessConfig,
    augmenter: Optional[PairedAugmenter],
    drop_empty: bool = True,
    epoch_seed: Optional[int] = None,
    cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield ``(image_float32, mask_uint8)`` for every usable record."""
    if epoch_seed is not None:
        assert augmenter is not None
        augmenter.reseed(epoch_seed)

    for record in records:
        if record.label_path is None:
            continue
        try:
            if cache is not None and record.sample_id in cache:
                image, mask = cache[record.sample_id]
                image, mask, _ = prepare_arrays(image, mask, config, augmenter)
                normalised = normalize_image(image, config)
            else:
                sample = preprocess_pair(
                    image_path=record.image_path,
                    mask_path=record.label_path,
                    config=config,
                    augmenter=augmenter,
                    rover_mask_path=record.rover_mask_path,
                    range_mask_path=record.range_mask_path,
                    sample_id=record.sample_id,
                )
                normalised = sample.image
                mask = sample.mask
        except Exception as exc:  # pragma: no cover - corrupt file guard
            print(f"[data_loader] skipping {record.sample_id}: {exc}")
            continue

        if drop_empty and not np.any(mask != IGNORE_INDEX):
            # An image whose whole label is NULL contributes nothing to the
            # loss - it would only waste compute.
            continue

        yield normalised, mask


# ---------------------------------------------------------------------------
# Keras Sequence
# ---------------------------------------------------------------------------
def _tf():
    """Import TensorFlow lazily so the module can be used without it."""
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "TensorFlow is required for the data loader.\n"
            "Install it with:  pip install tensorflow\n"
            f"(original error: {exc})"
        )
    return tf


class AI4MarsSequence:
    """Keras-compatible sequence over one split of AI4Mars.

    Example
    -------
    ::

        seq = AI4MarsSequence(records["train"], config, batch_size=8, training=True)
        model.fit(seq, epochs=50, validation_data=seq_val)
    """

    def __init__(
        self,
        records: Sequence[SampleRecord],
        config: Optional[PreprocessConfig] = None,
        batch_size: int = 8,
        training: bool = False,
        drop_empty: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.records = list(records)
        self.config = config or PreprocessConfig()
        self.batch_size = batch_size
        self.training = training
        self.drop_empty = drop_empty
        self.seed = self.config.seed if seed is None else seed
        self.augmenter = PairedAugmenter(self.config.augmentation, seed=self.seed)
        self._epoch = 0
        self._length = self._count_usable()

    # -- helpers ------------------------------------------------------------
    def _count_usable(self) -> int:
        """Number of samples that survive the 'drop empty masks' filter."""
        if not self.training or not self.config.drop_empty_masks:
            return len(self.records)
        count = 0
        for record in self.records:
            if record.label_path is None:
                continue
            try:
                from preprocessing import encode_mask, load_mask

                mask = encode_mask(load_mask(record.label_path))
            except Exception:  # pragma: no cover
                continue
            if np.any(mask != IGNORE_INDEX):
                count += 1
        return count

    def __len__(self) -> int:
        return int(np.ceil(self._length / self.batch_size))

    def on_epoch_end(self) -> None:
        """Called by Keras after every epoch - re-seeds the augmentation RNG.

        Re-seeding with ``seed + epoch`` gives a *different but reproducible*
        augmentation stream in every epoch, which is exactly what we want.
        """
        self._epoch += 1
        self.augmenter.reseed(self.seed + self._epoch)

    # -- keras API ----------------------------------------------------------
    def __getitem__(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        batch_records = self.records[index * self.batch_size:(index + 1) * self.batch_size]
        images, masks = [], []
        for record in batch_records:
            if record.label_path is None:
                continue
            sample = preprocess_pair(
                image_path=record.image_path,
                mask_path=record.label_path,
                config=self.config,
                augmenter=self.augmenter if self.training else None,
                rover_mask_path=record.rover_mask_path,
                range_mask_path=record.range_mask_path,
                sample_id=record.sample_id,
            )
            if self.config.drop_empty_masks and not np.any(sample.mask != IGNORE_INDEX):
                continue
            images.append(sample.image)
            masks.append(sample.mask)

        while len(images) < self.batch_size:  # pragma: no cover - tiny splits
            images.append(np.zeros((*self.config.image_size[::-1], 3), np.float32))
            masks.append(np.full(self.config.image_size[::-1], IGNORE_INDEX, np.uint8))
        return np.stack(images).astype(np.float32), np.stack(masks).astype(np.uint8)

    # -- introspection ------------------------------------------------------
    def class_counts(self) -> Dict[int, int]:
        """Pixel counts per class over the whole split (computed once)."""
        counts = {c: 0 for c in range(NUM_CLASSES)}
        ignore = 0
        for record in self.records:
            if record.label_path is None:
                continue
            from preprocessing import encode_mask, load_mask

            mask = encode_mask(load_mask(record.label_path))
            values, nums = np.unique(mask, return_counts=True)
            for value, num in zip(values.tolist(), nums.tolist()):
                if value == IGNORE_INDEX:
                    ignore += num
                elif value in counts:
                    counts[value] += num
        counts["ignore"] = ignore
        return counts


# ---------------------------------------------------------------------------
# tf.data pipeline
# ---------------------------------------------------------------------------
def build_tf_dataset(
    records: Sequence[SampleRecord],
    config: Optional[PreprocessConfig] = None,
    training: bool = False,
    batch_size: int = 8,
    prefetch: bool = True,
    seed: Optional[int] = None,
    repeat: bool = False,
    cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
):
    """Build a ``tf.data.Dataset`` over one split.

    The dataset yields the pair ``(image, mask)`` - Keras interprets the
    first element as the input and the second one as the target, so the
    same batch can be used with a plain loss *and* with a metric that
    needs the ground truth (e.g. a masked confusion matrix).

    Parameters
    ----------
    repeat:
        Make the dataset infinite.  Keras needs this when the number of steps
        per epoch is given explicitly (``model.fit(..., steps_per_epoch=n)``),
        because a ``from_generator`` dataset is consumed once and would
        otherwise starve the second epoch.
    cache:
        Optional pre-decoded frames (see :func:`preload_records`).  When it is
        given the frames are read from RAM instead of from disk.
    """
    tf = _tf()
    config = config or PreprocessConfig()
    seed = config.seed if seed is None else seed

    # The augmentation belongs to the *training* stream only.  A validation
    # stream must be deterministic: the same frame has to produce the same
    # batch in every epoch, otherwise the validation loss measures the
    # augmentation instead of the model.
    augmenter = PairedAugmenter(config.augmentation, seed=seed) if training else None
    records = list(records)

    def generator():
        for image, mask in _iter_samples(
            records, config, augmenter,
            drop_empty=config.drop_empty_masks,
            epoch_seed=None,
            cache=cache,
        ):
            yield image, mask

    signature = (
        tf.TensorSpec(shape=(*config.image_size[::-1], 3), dtype=tf.float32),
        tf.TensorSpec(shape=config.image_size[::-1], dtype=tf.uint8),
    )
    dataset = tf.data.Dataset.from_generator(generator, output_signature=signature)

    if repeat:
        dataset = dataset.repeat()
    if training:
        dataset = dataset.shuffle(
            buffer_size=min(4096, max(1, len(records))),
            seed=seed,
            reshuffle_each_iteration=True,
        )
    dataset = dataset.batch(batch_size, drop_remainder=False)
    if prefetch:
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------
def create_dataloaders(
    processed_dir: Path = PATHS.processed,
    config: Optional[PreprocessConfig] = None,
    batch_size: int = 8,
    seed: Optional[int] = None,
) -> Tuple["object", "object", "object", Dict[str, List[SampleRecord]]]:
    """Create the train / validation / test loaders in one call.

    Returns
    -------
    (train_ds, val_ds, test_ds, records)
        Three ``tf.data.Dataset`` objects and the underlying record lists.
    """
    config = config or PreprocessConfig()
    records = load_split_records(processed_dir)

    train_ds = build_tf_dataset(records["train"], config, training=True,
                                 batch_size=batch_size, seed=seed, repeat=True)
    val_ds = build_tf_dataset(records["val"], config, training=False,
                              batch_size=batch_size, seed=seed, repeat=True)
    test_ds = build_tf_dataset(records["test"], config, training=False,
                               batch_size=batch_size, seed=seed, repeat=True)
    return train_ds, val_ds, test_ds, records


def split_summary(records: Dict[str, List[SampleRecord]]) -> Dict[str, object]:
    """A small dictionary describing the split (for logging / the report)."""
    return {
        split: {
            "images": len(items),
            "groups": len({r.group for r in items}),
        }
        for split, items in records.items()
    }


if __name__ == "__main__":  # pragma: no cover
    print("AI4Mars data loader")
    print("-" * 60)
    try:
        recs = load_split_records()
        print(json.dumps(split_summary(recs), indent=2))
    except FileNotFoundError as exc:
        print(exc)
