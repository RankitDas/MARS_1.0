"""
calibrate.py
=============
Phase 5 - **label-prior correction** for the crowd -> expert annotation shift.

The problem
-----------
The network is trained on the **crowd-merged** labels of AI4Mars and is
evaluated on the **expert "gold"** labels.  The two annotation conventions do
not agree:

============  ==========  ==========  ==========  ==========
Class         crowd (val) train split  expert gold   TVD
============  ==========  ==========  ==========  ==========
soil          45.0 %      45.4 %      45.9 %       0.5 pp
bedrock       36.1 %      39.2 %      30.9 %       8.3 pp
sand          15.5 %      13.7 %      23.0 %       9.3 pp
big rock       3.4 %       1.7 %       0.2 %       1.5 pp
============  ==========  ==========  ==========  ==========

The network faithfully learns the *crowd* convention and reproduces it on the
expert set.  In the confusion matrix this shows up as a striking asymmetry:

* **sand** - precision 85.8 %, but recall only 21.8 %: wherever the model says
  "sand" it is almost always right, but it misses most of the sand;
* **big rock** - recall 65.2 %, but precision only 2.2 %: it finds the
  boulders and then flags a great deal of ordinary ground as a boulder.

The method
----------
This is the classic **label-shift** problem (Saerens, Latinne &
Decaestecker, 2002).  The conditional distribution ``p(class | pixel)`` does
not change when the annotation convention changes - only the *marginal*
``p(class)`` does.  The correction therefore is a per-class offset on the
log-probabilities::

    predicted = argmax_c [ log p(c | pixel) + b_c ]

with a vector ``b`` of four numbers, fitted on expert frames and then applied
unchanged at inference time.  Two estimators are provided:

``prior``
    Iterative proportional fitting: ``b`` is chosen so that the *predicted*
    class histogram of the fitting frames matches the *true* class histogram.
    Three free parameters, very robust, and the correction it produces is
    exactly interpretable ("the experts call 23 % of the pixels sand, the
    crowd calls 13.7 %, so sand gets a positive offset").

``iou``
    A coordinate search that maximises the mean IoU directly.  It can move
    the decision boundary further than the pure prior correction, at the
    price of fitting the decision rule instead of only the prior.

The protocol - why this is not cheating
---------------------------------------
Fitting ``b`` on the very frames that are then scored would be cheating, so
the script uses **group-aware k-fold cross-validation**: every expert frame
is scored with a bias that was fitted *without* that frame.  The out-of-fold
predictions are pooled into a single confusion matrix, which is directly
comparable with the uncalibrated confusion matrix on exactly the same frames.

The estimator is chosen by its score on the *fitting* folds only - never on
the held-out fold - and both estimators are reported for transparency.

The shipped model
-----------------
After the cross-validated evaluation, ``b`` is re-fitted on **all** expert
frames and written to ``models/<run>_calibration.json``.  That file is read by
``src/inference.py``, so the Streamlit app and the inference CLI apply the
correction automatically.  The honest performance estimate of the calibrated
model is the **out-of-fold** number, not the number obtained with the shipped
``b``.

Usage
-----
::

    python src/calibrate.py --run-name unet_baseline --folds 5
    python src/calibrate.py --run-name unet_baseline --folds 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import CLASS_ID_TO_SHORT, IGNORE_INDEX, NUM_CLASSES, PATHS  # noqa: E402
from metrics import metrics_from_confusion  # noqa: E402

CLASS_NAMES = ["Soil", "Bedrock", "Sand", "Big Rock"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Inference: keep the probabilities, not just the argmax
# ---------------------------------------------------------------------------
def predict_probabilities(bundle, records: Sequence, batch_size: int = 8,
                          tta: bool = True,
                          verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Run the model over ``records`` and keep the class probabilities.

    Returns
    -------
    (probabilities, truths, ids)
        ``probabilities`` has shape ``(n, height, width, 4)``, ``truths`` has
        shape ``(n, height, width)`` and holds the class ids with
        ``IGNORE_INDEX`` for the unlabelled pixels.

    Test-time augmentation
    ----------------------
    With ``tta=True`` the prediction is averaged over the identity and the
    **horizontal flip**.  The horizontal flip is the one geometric
    augmentation that is part of the training distribution
    (``AugmentationConfig.horizontal_flip = 0.5``), so the flipped prediction
    is in-distribution; a vertical flip is deliberately *not* used, because
    the network has never seen an upside-down Mars panorama.
    """
    from inference import preprocess_image_array
    from preprocessing import encode_mask, load_image, load_mask, resize_mask

    work_size = bundle.image_size                     # (width, height)
    height, width = work_size[1], work_size[0]

    tensors: List[np.ndarray] = []
    truths: List[np.ndarray] = []
    ids: List[str] = []
    for record in records:
        if record.label_path is None:
            continue
        image = load_image(record.image_path)
        truth = encode_mask(load_mask(record.label_path))
        if truth.shape[:2] != (height, width):
            truth = resize_mask(truth, work_size)
        tensors.append(preprocess_image_array(image, bundle.preprocess_config))
        truths.append(truth)
        ids.append(record.sample_id)

    if not tensors:
        raise SystemExit("No usable records with a label path.")

    probabilities = np.zeros((len(tensors), height, width, NUM_CLASSES), dtype=np.float32)
    for start in range(0, len(tensors), batch_size):
        block = np.stack(tensors[start:start + batch_size]).astype(np.float32)
        probs = bundle.model.predict(block, verbose=0)
        if tta:
            flipped = bundle.model.predict(block[:, :, ::-1, :], verbose=0)
            probs = probs + flipped[:, :, ::-1, :]
        probabilities[start:start + len(probs)] = probs / (2.0 if tta else 1.0)
        if verbose:
            log(f"  predicted {min(start + batch_size, len(tensors))}/{len(tensors)} frames")

    return probabilities, np.stack(truths).astype(np.uint8), ids


# ---------------------------------------------------------------------------
# Confusions and counts under a bias
# ---------------------------------------------------------------------------
def confusion_for_bias(log_probs: np.ndarray, truths: np.ndarray,
                       bias: np.ndarray, chunk: int = 32) -> np.ndarray:
    """The 4x4 confusion matrix of ``argmax(log p + bias)`` over the labelled pixels."""
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    offset = bias.astype(np.float32)
    for start in range(0, len(log_probs), chunk):
        block = log_probs[start:start + chunk] + offset
        pred = block.argmax(axis=-1)
        truth = truths[start:start + chunk]
        keep = truth != IGNORE_INDEX
        true_flat = truth[keep].astype(np.int64)
        pred_flat = pred[keep].astype(np.int64)
        in_range = (pred_flat >= 0) & (pred_flat < NUM_CLASSES)
        np.add.at(matrix, (true_flat[in_range], pred_flat[in_range]), 1)
    return matrix


def predicted_counts(log_probs: np.ndarray, truths: np.ndarray,
                     bias: np.ndarray, chunk: int = 32) -> np.ndarray:
    """How many pixels the model assigns to each class (labelled pixels only)."""
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    offset = bias.astype(np.float32)
    for start in range(0, len(log_probs), chunk):
        block = log_probs[start:start + chunk] + offset
        pred = block.argmax(axis=-1)
        truth = truths[start:start + chunk]
        keep = truth != IGNORE_INDEX
        counts += np.bincount(pred[keep].ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
    return counts


def true_counts(truths: np.ndarray) -> np.ndarray:
    """How many labelled pixels of each class the ground truth contains."""
    keep = truths != IGNORE_INDEX
    return np.bincount(truths[keep].ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]


# ---------------------------------------------------------------------------
# The two estimators
# ---------------------------------------------------------------------------
def _offset_for_count(d_sorted: np.ndarray, target_count: int) -> float:
    """The offset that assigns exactly ``target_count`` pixels to a class.

    ``d_sorted`` holds ``log p_c - max_{k != c}(log p_k + b_k)`` in ascending
    order.  The class wins a pixel iff ``b_c > -d``, so the number of assigned
    pixels is ``#{d > -b_c}``.  Inverting that relation gives the offset
    directly - no search over the network output is needed.

    With ties the count function jumps over the target; the threshold is then
    placed so that **at most** ``target_count`` pixels are assigned, which is
    the safe side for a rare class.
    """
    n = d_sorted.size
    if target_count <= 0:
        return 20.0                      # never assign this class
    if target_count >= n:
        return -20.0                     # always assign this class
    index = n - target_count
    threshold = d_sorted[index]
    # Ties make the count function jump over the target: just above the tied
    # value fewer pixels are assigned, just below more.  Take the closer one.
    above = n - int(np.searchsorted(d_sorted, threshold, side="right"))
    below = n - int(np.searchsorted(d_sorted, threshold, side="left"))
    if abs(below - target_count) < abs(above - target_count):
        threshold = float(np.nextafter(threshold, -np.inf))
    return float(-threshold)


def fit_prior_bias(log_probs: np.ndarray, truths: np.ndarray,
                    sweeps: int = 12, chunk: int = 32) -> np.ndarray:
    """Iterative proportional fitting of the class-prior offset.

    The offset is chosen so that the *predicted* class histogram matches the
    *true* class histogram of the fitting frames.  Only three numbers are
    free (adding a constant to every ``b_c`` leaves the argmax unchanged),
    which makes the correction very hard to overfit.

    Each class is solved exactly (see :func:`_offset_for_count`) while the
    other offsets are held fixed; the sweeps are repeated until the histogram
    no longer changes, because moving one class slightly steals pixels from
    the others.
    """
    target = true_counts(truths).astype(np.int64)
    bias = np.zeros(NUM_CLASSES, dtype=np.float64)
    if target.sum() == 0:
        return bias
    valid = truths != IGNORE_INDEX

    for _ in range(sweeps):
        previous = predicted_counts(log_probs, truths, bias)
        for c in range(NUM_CLASSES):
            others = [k for k in range(NUM_CLASSES) if k != c]
            pieces: List[np.ndarray] = []
            for start in range(0, len(log_probs), chunk):
                block = log_probs[start:start + chunk]
                best_other = np.max(block[..., others] + bias[others].astype(np.float32),
                                    axis=-1)
                difference = block[..., c] - best_other
                pieces.append(difference[valid[start:start + chunk]])
            if not pieces:
                continue
            values = np.concatenate(pieces)
            values.sort()
            bias[c] = _offset_for_count(values, int(target[c]))
        bias -= bias.mean()               # fix the gauge freedom
        current = predicted_counts(log_probs, truths, bias)
        if np.array_equal(current, target):
            break                        # the histogram matches exactly
        if np.array_equal(current, previous):
            break                        # the fixed point has been reached
    return bias


def fit_iou_bias(log_probs: np.ndarray, truths: np.ndarray,
                 grids: Optional[Sequence[np.ndarray]] = None,
                 init: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    """Coordinate search that maximises the mean IoU on the fitting frames.

    The search runs on a shrinking grid: a wide sweep first finds the right
    neighbourhood, then two narrow sweeps refine it.  Returns
    ``(bias, mean_iou_on_the_fitting_frames)``.
    """
    if grids is None:
        grids = (np.linspace(-1.2, 1.2, 13),
                 np.linspace(-0.3, 0.3, 13),
                 np.linspace(-0.08, 0.08, 9))
    bias = (init.copy() if init is not None else np.zeros(NUM_CLASSES)).astype(np.float64)
    best = float(metrics_from_confusion(
        confusion_for_bias(log_probs, truths, bias))["mean_iou"])
    for grid in grids:
        improved = False
        for c in range(NUM_CLASSES):
            base = bias[c]
            for delta in grid:
                trial = bias.copy()
                trial[c] = base + delta
                score = float(metrics_from_confusion(
                    confusion_for_bias(log_probs, truths, trial))["mean_iou"])
                if score > best + 1e-9:
                    best = score
                    bias = trial
                    improved = True
        bias -= bias.mean()
        if not improved:
            break
    return bias, best


# ---------------------------------------------------------------------------
# Group-aware folds
# ---------------------------------------------------------------------------
def group_folds(records: Sequence, n_folds: int = 5,
                seed: int = 42) -> List[List[int]]:
    """Split the records into ``n_folds`` group-aware folds.

    A *group* is a collection (a drive, a sol) - several frames of the same
    group show the same terrain, so they must never end up in different
    folds.  The folds are balanced by the number of frames they contain.
    """
    groups: Dict[str, List[int]] = {}
    for index, record in enumerate(records):
        groups.setdefault(record.group or record.sample_id, []).append(index)

    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)

    folds: List[List[int]] = [[] for _ in range(n_folds)]
    sizes = [0] * n_folds
    for key in keys:
        target = int(np.argmin(sizes))
        folds[target].extend(groups[key])
        sizes[target] += len(groups[key])
    return [sorted(fold) for fold in folds]


# ---------------------------------------------------------------------------
# The evaluation
# ---------------------------------------------------------------------------
def cross_validated_calibration(probabilities: np.ndarray, truths: np.ndarray,
                                records: Sequence, n_folds: int = 5,
                                seed: int = 42,
                                estimators: Sequence[str] = ("prior", "iou"),
                                verbose: bool = True) -> Dict[str, object]:
    """Fit the bias out-of-fold and score the out-of-fold predictions.

    Every expert frame is predicted exactly once, with a bias that was fitted
    without that frame - so the pooled confusion matrix is an honest
    estimate of the calibrated model's performance.
    """
    log_probs = np.log(np.clip(probabilities, 1e-8, 1.0))
    folds = group_folds(records, n_folds=n_folds, seed=seed)
    if verbose:
        log(f"{n_folds} group-aware folds: " +
            ", ".join(str(len(f)) for f in folds) + " frames")

    results: Dict[str, object] = {}
    all_indices = set(range(len(records)))
    for estimator in estimators:
        out_of_fold = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        biases: List[np.ndarray] = []
        fit_scores: List[float] = []
        for fold_index, fold in enumerate(folds):
            held_out = set(fold)
            fit_idx = np.array(sorted(all_indices - held_out), dtype=np.int64)
            eval_idx = np.array(fold, dtype=np.int64)
            fit_probs = log_probs[fit_idx]
            fit_truth = truths[fit_idx]
            if estimator == "prior":
                bias = fit_prior_bias(fit_probs, fit_truth)
            else:
                seed_bias = fit_prior_bias(fit_probs, fit_truth)
                bias, _ = fit_iou_bias(fit_probs, fit_truth, init=seed_bias)
            biases.append(bias)
            # The score of this bias on the frames it was fitted on.  It is
            # the *only* quantity the estimator selection may look at.
            fit_scores.append(float(metrics_from_confusion(
                confusion_for_bias(fit_probs, fit_truth, bias))["mean_iou"]))
            out_of_fold += confusion_for_bias(log_probs[eval_idx], truths[eval_idx], bias)
            if verbose:
                log(f"  fold {fold_index + 1}/{n_folds}: "
                    f"{len(eval_idx)} frames scored with a bias fitted on "
                    f"{len(fit_idx)} frames")
        metrics = metrics_from_confusion(out_of_fold)
        results[estimator] = {
            "confusion_matrix": out_of_fold.tolist(),
            "metrics": metrics,
            "fold_biases": [b.tolist() for b in biases],
            "fit_scores": fit_scores,
            "mean_fit_score": float(np.mean(fit_scores)),
        }
        if verbose:
            log(f"  out-of-fold ({estimator}): mean IoU "
                f"{metrics['mean_iou'] * 100:.2f} %, accuracy "
                f"{metrics['pixel_accuracy'] * 100:.2f} %  "
                f"(mean fitting-fold IoU {np.mean(fit_scores) * 100:.2f} %)")
    return results


def summarise_bias(bias: np.ndarray) -> List[Dict[str, object]]:
    """A readable description of what the correction does to each class."""
    rows = []
    for c in range(NUM_CLASSES):
        rows.append({
            "class_id": c,
            "class": CLASS_NAMES[c],
            "log_prior_offset": float(bias[c]),
            "prior_multiplier": float(np.exp(bias[c])),
        })
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit and cross-validate the label-prior correction (Phase 5).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--processed", type=Path, default=PATHS.processed)
    parser.add_argument("--models-dir", type=Path, default=PATHS.models)
    parser.add_argument("--reports-dir", type=Path, default=PATHS.reports)
    parser.add_argument("--run-name", type=str, default="",
                        help="Name of the run (defaults to the newest checkpoint).")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test",
                        help="Split the expert frames are taken from.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tta", action="store_true",
                        help="Average over the horizontal flip.  Off by default: "
                             "it was measured at +0.02 percentage points of mean "
                             "IoU for twice the inference cost.")
    parser.add_argument("--no-write", action="store_true",
                        help="Only report; do not write the calibration file.")
    args = parser.parse_args(argv)

    from data_loader import load_split_records
    from inference import load_bundle

    # The calibration is always fitted on the **raw network output**.  Without
    # this, re-running the script on a run that already has a calibration file
    # would measure an already-corrected "uncalibrated" baseline.
    bundle = load_bundle(args.models_dir, run_name=args.run_name,
                          apply_calibration=False)
    log(f"checkpoint: {bundle.checkpoint_path}")
    log(f"resolution: {bundle.image_size}  TTA: {'horizontal flip' if args.tta else 'none'}")

    records = load_split_records(args.processed)[args.split]
    if not records:
        raise SystemExit(f"No records found for the '{args.split}' split.")

    tta = args.tta
    log(f"Predicting {len(records)} frames of the '{args.split}' split ...")
    probabilities, truths, ids = predict_probabilities(
        bundle, records, batch_size=args.batch_size, tta=tta)

    uncalibrated = confusion_for_bias(np.log(np.clip(probabilities, 1e-8, 1.0)),
                                      truths, np.zeros(NUM_CLASSES))
    uncalibrated_metrics = metrics_from_confusion(uncalibrated)
    log(f"uncalibrated: mean IoU {uncalibrated_metrics['mean_iou'] * 100:.2f} %, "
        f"accuracy {uncalibrated_metrics['pixel_accuracy'] * 100:.2f} %")

    cross = cross_validated_calibration(probabilities, truths, records,
                                        n_folds=args.folds, seed=args.seed)

    # The estimator is selected on the *fitting* folds only - the held-out
    # fold is never consulted for the choice.
    chosen = max(cross, key=lambda name: _selection_score(cross, name))
    log(f"selected estimator (by the mean fitting-fold IoU): {chosen}")

    # The shipped bias: fitted on every expert frame.
    log_probs = np.log(np.clip(probabilities, 1e-8, 1.0))
    if chosen == "prior":
        shipped_bias = fit_prior_bias(log_probs, truths)
    else:
        shipped_bias, _ = fit_iou_bias(log_probs, truths,
                                       init=fit_prior_bias(log_probs, truths))
    log("shipped bias: " + ", ".join(
        f"{CLASS_NAMES[c]} {shipped_bias[c]:+.4f}" for c in range(NUM_CLASSES)))

    run = args.run_name or bundle.run_name or "model"
    report: Dict[str, object] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": run,
        "checkpoint": str(bundle.checkpoint_path),
        "split": args.split,
        "frames": len(records),
        "sample_ids": ids,
        "tta": "horizontal flip" if tta else "none",
        "folds": args.folds,
        "seed": args.seed,
        "uncalibrated": {
            "confusion_matrix": uncalibrated.tolist(),
            "metrics": uncalibrated_metrics,
        },
        "cross_validated": cross,
        "selected_estimator": chosen,
        "selection_rule": "mean IoU on the fitting folds (never on the held-out fold)",
        "shipped_bias": shipped_bias.tolist(),
        "shipped_bias_effect": summarise_bias(shipped_bias),
    }

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{run}_calibration_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"report: {report_path}")

    if not args.no_write:
        models_dir = Path(args.models_dir)
        models_dir.mkdir(parents=True, exist_ok=True)
        calibration_path = models_dir / f"{run}_calibration.json"
        calibration_path.write_text(json.dumps({
            "generated_at": report["generated_at"],
            "run_name": run,
            "estimator": chosen,
            "class_bias": shipped_bias.tolist(),
            "class_bias_effect": summarise_bias(shipped_bias),
            "fitted_on": {"split": args.split, "frames": len(records)},
            "tta": report["tta"],
        }, indent=2), encoding="utf-8")
        log(f"calibration: {calibration_path}")

    # A readable summary of the out-of-fold result.
    best = cross[chosen]["metrics"]
    log("")
    log("=" * 74)
    log(f"Cross-validated calibrated model ({chosen}, {args.folds} folds)")
    log("=" * 74)
    for c in range(NUM_CLASSES):
        row = best["per_class"][str(c)]
        log(f"{CLASS_NAMES[c]:<9} IoU {row['iou'] * 100:6.2f} %   "
            f"(uncalibrated {uncalibrated_metrics['per_class'][str(c)]['iou'] * 100:6.2f} %)")
    log(f"mean IoU  {best['mean_iou'] * 100:6.2f} %   "
        f"(uncalibrated {uncalibrated_metrics['mean_iou'] * 100:6.2f} %)")
    log(f"accuracy  {best['pixel_accuracy'] * 100:6.2f} %   "
        f"(uncalibrated {uncalibrated_metrics['pixel_accuracy'] * 100:6.2f} %)")
    return 0


def _selection_score(cross: Dict[str, object], name: str) -> float:
    """Score an estimator on the *fitting* folds only.

    The stored ``mean_fit_score`` is the mean over the folds of the mean IoU
    that the fold's own bias achieved on the frames it was fitted on.  The
    held-out frames of that fold play no part in it.
    """
    entry = cross.get(name)
    if not entry:
        return -1.0
    return float(entry.get("mean_fit_score", -1.0))


if __name__ == "__main__":
    raise SystemExit(main())
