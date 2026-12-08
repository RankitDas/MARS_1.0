"""
train.py
========
Phase 4 - train the U-Net on the NASA AI4Mars split.

The script is deliberately boring and reproducible:

* every random seed is fixed (``--seed``),
* the split is read from ``dataset/processed/split_manifest.csv`` (the
  leakage-free split built in Phase 1),
* the preprocessing is the one from Phase 2 (``src/preprocessing.py``),
* the loss is the combined masked cross-entropy + Dice loss (``src/losses.py``),
* the metrics respect the NULL label (``src/metrics.py``),
* the best checkpoint, the resolved configuration and the full history are
  written to ``models/`` and ``outputs/``.

Usage
-----
::

    python src/train.py --epochs 30 --batch-size 8 --image-size 128 128
    python src/train.py --epochs 1 --limit-train 16 --limit-val 8   # smoke test

Notes
-----
The full NASA dataset is ~50 000 frames; the sample downloaded for this
project contains 268 training frames.  On a CPU-only machine a 128x128
U-Net with 32 base filters needs roughly 30-60 s per epoch, which is why the
default resolution is 128 rather than the full 1024.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import IGNORE_INDEX, NUM_CLASSES, PATHS  # noqa: E402
from losses import CombinedLoss, load_class_weights, weights_from_counts  # noqa: E402
from model import UNetConfig, build_unet, count_parameters  # noqa: E402
from preprocessing import PreprocessConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    """Make the run as reproducible as the hardware allows."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def _tf():
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "TensorFlow is required for training.\n"
            "Install it with:  pip install tensorflow\n"
            f"(original error: {exc})"
        )
    return tf


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the U-Net on the AI4Mars split (Phase 4).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--processed", type=Path, default=PATHS.processed,
                        help="Folder containing split_manifest.csv.")
    parser.add_argument("--models-dir", type=Path, default=PATHS.models,
                        help="Where the checkpoint and the configs are written.")
    parser.add_argument("--reports-dir", type=Path, default=PATHS.reports,
                        help="Where the training report is written.")
    parser.add_argument("--logs-dir", type=Path, default=PATHS.logs,
                        help="Where the CSV history is written.")
    parser.add_argument("--run-name", type=str, default="unet_baseline",
                        help="Name of the run (used for the file names).")
    parser.add_argument("--enhancement", choices=["none", "clahe"], default="none",
                        help="Histogram enhancement of the input frames. "
                             "'clahe' expects the dataset to hold CLAHE "
                             "enhanced images (see src/build_clahe_dataset.py).")
    parser.add_argument("--enhancement-preapplied", dest="enhancement_preapplied",
                        action="store_true", default=False,
                        help="The images on disk are already enhanced, so the "
                             "loader must not enhance them a second time.")

    # -- data ---------------------------------------------------------------
    parser.add_argument("--image-size", type=int, nargs=2, default=[128, 128],
                        metavar=("W", "H"), help="Working resolution.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--normalization", choices=["unit", "standardize"],
                        default="unit")
    parser.add_argument("--limit-train", type=int, default=0,
                        help="Use only the first N training frames (0 = all).")
    parser.add_argument("--limit-val", type=int, default=0,
                        help="Use only the first N validation frames (0 = all).")
    parser.add_argument("--no-cache", dest="cache", action="store_false",
                        default=True,
                        help="Read the frames from disk in every epoch instead "
                             "of keeping them decoded in RAM.")

    # -- model --------------------------------------------------------------
    parser.add_argument("--base-filters", type=int, default=32)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--attention", dest="attention", action="store_true",
                        default=True, help="Use attention gates on the skip connections.")
    parser.add_argument("--no-attention", dest="attention", action="store_false")
    parser.add_argument("--no-batch-norm", dest="batch_norm", action="store_false",
                        default=True, help="Disable batch normalisation.")
    parser.add_argument("--no-augmentation", dest="augmentation",
                        action="store_false", default=True,
                        help="Disable the geometric/photometric augmentation.")

    # -- optimisation -------------------------------------------------------
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--ce-weight", type=float, default=0.5)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--class-weight-power", type=float, default=0.5,
                        help="0 = uniform, 1 = full inverse frequency.")
    parser.add_argument("--use-measured-weights", action="store_true",
                        help="Use the class weights measured by Phase 2 "
                             "(outputs/reports/preprocessing_report.json).")
    parser.add_argument("--early-stopping", type=int, default=8,
                        help="Stop after N epochs without improvement (0 = off).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true",
                        help="Ask TensorFlow for deterministic kernels (slower).")
    parser.add_argument("--threads", type=int, default=0,
                        help="Limit the CPU threads used by TensorFlow (0 = auto).")
    return parser


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(args: argparse.Namespace) -> Dict[str, object]:
    tf = _tf()
    from data_loader import load_split_records, split_summary

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.logs_dir.mkdir(parents=True, exist_ok=True)

    if args.threads:
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    if args.deterministic:
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:  # pragma: no cover
            pass

    set_seed(args.seed)

    # ---- data -------------------------------------------------------------
    log("Reading the leakage-free split ...")
    records = load_split_records(args.processed)
    summary = split_summary(records)
    train_records = list(records["train"])
    val_records = list(records["val"])
    if args.limit_train:
        train_records = train_records[:args.limit_train]
    if args.limit_val:
        val_records = val_records[:args.limit_val]
    if not train_records:
        raise SystemExit("No training records found - run build_splits.py first.")
    log(f"train: {len(train_records)} frames | val: {len(val_records)} frames")

    # ---- configuration ----------------------------------------------------
    preprocess_config = PreprocessConfig(
        image_size=(args.image_size[0], args.image_size[1]),
        normalization=args.normalization,
    )
    preprocess_config.augmentation.enabled = bool(args.augmentation)

    # The histogram enhancement is a property of the *dataset*, not a free
    # flag: when the CLAHE dataset is used, the training script picks up the
    # exact parameters from the dataset's own report, so the training
    # distribution and the serving distribution cannot drift apart.
    if args.enhancement == "clahe":
        from enhancement import ClaheConfig

        clahe_report = Path(args.processed) / "clahe_report.json"
        config_dict: Optional[Dict[str, object]] = None
        if clahe_report.exists():
            import json

            config_dict = json.loads(clahe_report.read_text(encoding="utf-8")).get("enhancement")
        preprocess_config.enhancement = ClaheConfig.from_dict(config_dict).to_dict()
        preprocess_config.enhancement_preapplied = bool(args.enhancement_preapplied)
        log(f"Histogram enhancement: {preprocess_config.enhancement} "
            f"(pre-applied on disk: {preprocess_config.enhancement_preapplied})")
    else:
        preprocess_config.enhancement = {"method": "none"}
        preprocess_config.enhancement_preapplied = False

    model_config = UNetConfig(
        num_classes=NUM_CLASSES,
        base_filters=args.base_filters,
        depth=args.depth,
        dropout=args.dropout,
        attention=bool(args.attention),
        batch_norm=bool(args.batch_norm),
    )
    model_config.validate((args.image_size[1], args.image_size[0]))

    # ---- class weights ----------------------------------------------------
    if args.use_measured_weights:
        class_weights = load_class_weights(args.reports_dir / "preprocessing_report.json")
        log(f"Using the class weights measured in Phase 2: "
            f"{ {k: round(v, 3) for k, v in class_weights.items()} }")
    else:
        from preprocessing import compute_class_weights

        mask_paths = [r.label_path for r in train_records if r.label_path is not None]
        measured = compute_class_weights(mask_paths)
        class_weights = weights_from_counts(measured["counts"], power=args.class_weight_power)
        log(f"Class weights (power={args.class_weight_power}): "
            f"{ {k: round(v, 3) for k, v in class_weights.items()} }")

    # ---- model ------------------------------------------------------------
    log("Building the U-Net ...")
    model = build_unet(model_config, input_size=(args.image_size[0], args.image_size[1]))
    model.summary(print_fn=lambda line: print("    " + line))
    n_params = count_parameters(model)
    log(f"Trainable parameters: {n_params:,}")

    loss = CombinedLoss(class_weights=class_weights,
                        ce_weight=args.ce_weight,
                        dice_weight=args.dice_weight,
                        ignore_index=IGNORE_INDEX)

    from metrics import default_metrics

    metrics = default_metrics(NUM_CLASSES, IGNORE_INDEX)
    metric_names = [m.name for m in metrics]
    log(f"Metrics: {', '.join(metric_names)}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=loss,
        metrics=metrics,
    )

    # ---- data pipelines ---------------------------------------------------
    from data_loader import build_tf_dataset

    log("Building the tf.data pipelines ...")
    train_cache = None
    val_cache = None
    if args.cache:
        from data_loader import preload_records

        log("Pre-loading the training frames into RAM ...")
        train_cache = preload_records(train_records, preprocess_config)
        log("Pre-loading the validation frames into RAM ...")
        val_cache = preload_records(val_records, preprocess_config)

    train_ds = build_tf_dataset(train_records, preprocess_config, training=True,
                                batch_size=args.batch_size, seed=args.seed,
                                repeat=True, cache=train_cache)
    val_ds = build_tf_dataset(val_records, preprocess_config, training=False,
                              batch_size=args.batch_size, seed=args.seed,
                              repeat=True, cache=val_cache)

    steps_per_epoch = max(1, int(np.ceil(len(train_records) / args.batch_size)))
    validation_steps = max(1, int(np.ceil(len(val_records) / args.batch_size)))
    log(f"steps per epoch: {steps_per_epoch} (train) / {validation_steps} (val)")

    # ---- callbacks --------------------------------------------------------
    checkpoint_path = args.models_dir / f"{args.run_name}_best.keras"
    history_path = args.logs_dir / f"{args.run_name}_history.csv"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(history_path), append=False),
    ]
    if args.early_stopping:
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=args.early_stopping,
            restore_best_weights=True, verbose=1,
        ))

    # ---- fit --------------------------------------------------------------
    log(f"Training for {args.epochs} epoch(s) on {args.image_size[0]}x{args.image_size[1]} ...")
    started = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        shuffle=False,
        verbose=2,
    )
    duration = time.time() - started

    # ---- save -------------------------------------------------------------
    log("Saving the model, the config and the report ...")
    final_path = args.models_dir / f"{args.run_name}_final.keras"
    model.save(str(final_path))

    # The preprocessing config is the contract between training and the app.
    preprocess_config.save(args.models_dir / "preprocessing_config.json")

    training_config = {
        "run_name": args.run_name,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "ce_weight": args.ce_weight,
        "dice_weight": args.dice_weight,
        "class_weights": {str(k): v for k, v in class_weights.items()},
        "class_weight_power": args.class_weight_power,
        "use_measured_weights": bool(args.use_measured_weights),
        "early_stopping": args.early_stopping,
        "trainable_parameters": n_params,
        "split": summary,
        "train_frames": len(train_records),
        "val_frames": len(val_records),
        "preload_cache": bool(args.cache),
        "preprocess_config": preprocess_config.to_dict(),
        "model_config": model_config.to_dict(),
        "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
        "duration_seconds": round(duration, 1),
        "checkpoint": str(checkpoint_path),
        "final_model": str(final_path),
    }
    (args.models_dir / f"{args.run_name}_training_config.json").write_text(
        json.dumps(training_config, indent=2), encoding="utf-8")

    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    best_epoch = int(np.argmin(history_dict.get("val_loss", [0.0])))
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "training_config": training_config,
        "metric_names": metric_names,
        "history": history_dict,
        "best_epoch": best_epoch + 1,
        "best": {
            "val_loss": float(history_dict.get("val_loss", [float("nan")])[best_epoch]),
            **{k: float(v[best_epoch]) for k, v in history_dict.items()
               if k.startswith("val_") and k != "val_loss"},
        },
    }
    report_path = args.reports_dir / f"{args.run_name}_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ---- summary ----------------------------------------------------------
    print()
    print("=" * 74)
    print(f"Training finished in {duration / 60:.1f} min")
    print("=" * 74)
    print(f"best epoch        : {best_epoch + 1}")
    for key, value in report["best"].items():
        print(f"  {key:<22}: {value:.4f}")
    print(f"checkpoint        : {checkpoint_path}")
    print(f"report            : {report_path}")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
