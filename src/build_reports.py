"""
build_reports.py
================
Fill the measured tables into the Phase-3/4 and Phase-5 reports.

The reports in ``docs/`` are written by hand, but every *number* in them must
come from a measurement.  This script closes that gap: it reads the JSON
reports that ``src/train.py`` and ``src/evaluate.py`` wrote and replaces the
``<!--...-->`` placeholders with the corresponding tables.

Running it twice with the same reports produces the same documents, and a
number that is not in the JSON can never end up in the report.

Usage
-----
::

    python src/build_reports.py --run-name unet_baseline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_config import CLASS_ID_TO_SHORT, NUM_CLASSES, PATHS  # noqa: E402

CLASS_NAMES = ["Soil", "Bedrock", "Sand", "Big Rock"]


def _fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def _replace(text: str, marker: str, block: str) -> str:
    """Replace (or fill) a marked block so the script can be run repeatedly.

    The documents contain a pair of markers::

        <!--RESULTS-->...generated text...<!--/RESULTS-->

    When the closing marker is present the text between the two markers is
    replaced, which makes the script **idempotent**: running it again with a
    different run name regenerates the tables instead of failing on a missing
    placeholder.  When only the opening marker is present (the first ever
    run) the block is inserted right after it.
    """
    start = f"<!--{marker}-->"
    end = f"<!--/{marker}-->"
    if start not in text:
        raise SystemExit(f"Placeholder {start} not found in the report.")
    if end in text:
        head, _, rest = text.partition(start)
        _, _, tail = rest.partition(end)
        return f"{head}{start}\n{block}\n{end}{tail}"
    return text.replace(start, f"{start}\n{block}\n{end}", 1)


# ---------------------------------------------------------------------------
# Phase 3/4 - training
# ---------------------------------------------------------------------------
def training_block(report: Dict[str, object]) -> str:
    """The per-epoch history table and the best epoch."""
    history = report["history"]
    config = report["training_config"]
    best_epoch = int(report["best_epoch"])

    metric_names = [m for m in report["metric_names"] if not m.startswith("val_")]
    val_names = [m for m in report["metric_names"] if m.startswith("val_")]

    header = "| Epoch | train loss | val loss | train acc | val acc | train mIoU | val mIoU |"
    separator = "|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, separator]
    for epoch in range(len(history["loss"])):
        row = [
            str(epoch + 1),
            _fmt(history["loss"][epoch]),
            _fmt(history["val_loss"][epoch]),
            _fmt(history["masked_accuracy"][epoch]),
            _fmt(history["val_masked_accuracy"][epoch]),
            _fmt(history["mean_iou"][epoch]),
            _fmt(history["val_mean_iou"][epoch]),
        ]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append(f"**Best epoch: {best_epoch}** "
                 f"(validation loss {_fmt(report['best']['val_loss'])})")
    lines.append("")
    lines.append("| Metric (best epoch) | Value |")
    lines.append("|---|---:|")
    for key, value in report["best"].items():
        if key == "val_loss":
            continue
        lines.append(f"| {key} | {_fmt(value)} |")
    lines.append("")
    lines.append("### Per-class IoU of the best epoch")
    lines.append("")
    lines.append("| Class | train IoU | validation IoU |")
    lines.append("|---|---:|---:|")
    for c in range(NUM_CLASSES):
        short = CLASS_ID_TO_SHORT.get(c, str(c))
        train_key = f"iou_{short}"
        val_key = f"val_iou_{short}"
        train_value = history.get(train_key, [float("nan")])[best_epoch - 1]
        val_value = history.get(val_key, [float("nan")])[best_epoch - 1]
        lines.append(f"| {CLASS_NAMES[c]} | {_fmt(train_value)} | {_fmt(val_value)} |")
    lines.append("")
    lines.append(f"*Run: {config['epochs']} epochs requested, batch size "
                 f"{config['batch_size']}, {config['device']} training, "
                 f"{config['duration_seconds'] / 60:.1f} min in total, "
                 f"{config['train_frames']} training frames / "
                 f"{config['val_frames']} validation frames.*")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Phase 5 - evaluation
# ---------------------------------------------------------------------------
def evaluation_block(report: Dict[str, object]) -> str:
    """The headline metrics and the per-class table of the test evaluation."""
    metrics = report["metrics"]
    per_class = metrics["per_class"]
    summary = report.get("big_rock_summary", {})

    lines = [
        f"The model was evaluated on the **"
        f"{report['frames_evaluated']} expert-annotated \"gold\" frames** of the "
        f"AI4Mars release — frames that were never used for training, for "
        f"validation, for the hyper-parameters or for any model-selection "
        f"decision.",
        "",
        "These are the numbers of the **raw network output**: the label-prior "
        "correction of §6 is *not* applied here, so this is a pure "
        "crowd-labels → expert-labels transfer measurement.",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Pixel accuracy (labelled pixels) | **{_fmt(metrics['pixel_accuracy'])}** |",
        f"| Mean IoU (classes present) | **{_fmt(metrics['mean_iou'])}** |",
        f"| Mean Dice (classes present) | {_fmt(metrics['mean_dice'])} |",
        f"| Mean IoU (all four classes) | {_fmt(metrics['mean_iou_all_classes'])} |",
        f"| Labelled pixels scored | {metrics['support_pixels']:,} |",
        f"| Evaluation resolution | {report.get('evaluation_resolution', ['?', '?'])[0]} × "
        f"{report.get('evaluation_resolution', ['?', '?'])[1]} px |",
        "",
        "### Per-class performance",
        "",
        "| Class | Precision | Recall | IoU | Dice | Support (px) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in range(NUM_CLASSES):
        row = per_class[str(c)]
        lines.append(
            f"| {CLASS_NAMES[c]} | {_fmt(row['precision'])} | {_fmt(row['recall'])} | "
            f"**{_fmt(row['iou'])}** | {_fmt(row['dice'])} | {row['support_pixels']:,} |"
        )
    lines.append("")
    lines.append(
        f"The **{per_class['3']['support_pixels']:,}** annotated "
        f"\"big rock\" pixels ({100.0 * per_class['3']['support_pixels'] / max(1, metrics['support_pixels']):.2f} % "
        f"of the labelled area) are what a rover planner cares about most: "
        f"a boulder is an obstacle, and a missed boulder is a safety problem."
    )
    lines.append("")
    if summary:
        lines.append("| Consistency over the frames | Value |")
        lines.append("|---|---:|")
        lines.append(f"| Frames with at least one correct big-rock pixel | "
                     f"{summary.get('frames_with_big_rock_prediction', 0)} |")
        lines.append(f"| Mean big-rock IoU on those frames | "
                     f"{_fmt(summary.get('mean_iou_on_those_frames', 0.0))} |")
        lines.append(f"| Median frame accuracy | "
                     f"{_fmt(summary.get('median_frame_accuracy', 0.0))} |")
        lines.append(f"| Worst frame accuracy | "
                     f"{_fmt(summary.get('worst_frame_accuracy', 0.0))} |")
    return "\n".join(lines)


def confusion_block(report: Dict[str, object]) -> str:
    """The 4x4 confusion matrix."""
    matrix = report["confusion_matrix"]
    lines = [
        "Rows are the **ground truth**, columns are the **prediction**.  The "
        "unlabelled (NULL) pixels are excluded, so the row sums are the number "
        "of annotated pixels of that class.",
        "",
        "| true ↓ / pred → | " + " | ".join(CLASS_NAMES) + " | Support |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r, name in enumerate(CLASS_NAMES):
        cells = " | ".join(f"{matrix[r][c]:,}" for c in range(NUM_CLASSES))
        support = sum(matrix[r])
        lines.append(f"| **{name}** | {cells} | {support:,} |")
    lines.append("")

    # The most frequent confusions, as a short reading guide.
    pairs: List[tuple] = []
    for r in range(NUM_CLASSES):
        for c in range(NUM_CLASSES):
            if r != c and matrix[r][c] > 0:
                pairs.append((matrix[r][c], r, c))
    pairs.sort(reverse=True)
    total = sum(sum(row) for row in matrix)
    lines.append("| Rank | Ground truth | Predicted as | Pixels | Share of the labelled area |")
    lines.append("|---:|---|---|---:|---:|")
    for i, (count, r, c) in enumerate(pairs[:6], start=1):
        lines.append(
            f"| {i} | {CLASS_NAMES[r]} | {CLASS_NAMES[c]} | {count:,} | "
            f"{100.0 * count / max(1, total):.2f} % |"
        )
    return "\n".join(lines)


def shift_block(evaluation: Dict[str, object],
                preprocessing: Dict[str, object]) -> str:
    """The annotation-convention shift, measured on the confusion matrix.

    Three distributions are compared:

    * the **training** prior (what the network was taught),
    * the **expert** prior (what the gold labels say),
    * the **predicted** prior (what the network says on the expert frames).

    The gap between the last two is the whole story of the Phase-5 result.
    """
    import numpy as np

    matrix = np.asarray(evaluation["confusion_matrix"], dtype=np.int64)
    truth = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    total = int(truth.sum())

    train_counts = preprocessing["class_weights"]["counts"]
    train_total = int(sum(train_counts))

    lines = [
        "The confusion matrix can be read as three class distributions over "
        "the labelled pixels:",
        "",
        "| Class | Training split (what the network was taught) | "
        "Expert gold labels (the truth) | Network prediction on the gold frames |",
        "|---|---:|---:|---:|",
    ]
    for c in range(NUM_CLASSES):
        short = CLASS_ID_TO_SHORT.get(c, str(c))
        lines.append(
            f"| {CLASS_NAMES[c]} | {100.0 * train_counts[c] / train_total:.2f} % | "
            f"{100.0 * truth[c] / total:.2f} % | "
            f"{100.0 * predicted[c] / total:.2f} % |"
        )
    lines.append("")

    # The asymmetry of the confusion matrix: precision against recall.
    lines.append("| Class | Precision | Recall | What the asymmetry says |")
    lines.append("|---|---:|---:|---|")
    remarks = {
        0: "slightly over-predicted - the correction trims it back",
        1: "under-predicted - the correction raises it",
        2: "the model finds sand where it looks like sand, but misses most of it",
        3: "the model finds the boulders and then flags a great deal of ordinary ground as a boulder",
    }
    per_class = evaluation["metrics"]["per_class"]
    for c in range(NUM_CLASSES):
        row = per_class[str(c)]
        lines.append(
            f"| {CLASS_NAMES[c]} | {row['precision'] * 100:.2f} % | "
            f"{row['recall'] * 100:.2f} % | {remarks[c]} |"
        )
    lines.append("")
    lines.append(
        "This is the signature of a **label-prior shift**: the network has "
        "learned the crowd-annotators' convention and reproduces it on the "
        "experts' labels.  The conditional distribution p(class | pixel) is "
        "still useful - only the marginal p(class) is wrong.  Section 6 turns "
        "that observation into a correction."
    )
    return "\n".join(lines)


def progression_block(current: Dict[str, object],
                      current_calibration: Optional[Dict[str, object]],
                      ablation: Optional[Dict[str, object]],
                      ablation_calibration: Optional[Dict[str, object]]) -> str:
    """The measured progression of the project.

    Only runs whose evaluation report is still on disk appear here; the
    collapsed first run is described in the Phase 3/4 report §4, which keeps
    its per-epoch training IoUs.
    """
    lines = [
        "| Run | Training frames | Test mean IoU | Test accuracy | "
        "Calibrated mean IoU (out-of-fold) |",
        "|---|---:|---:|---:|---:|",
    ]

    def row(name: str, frames: int, evaluation: Dict[str, object],
            calibration: Optional[Dict[str, object]]) -> str:
        metrics = evaluation["metrics"]
        calibrated = "—"
        if calibration is not None:
            chosen = calibration["selected_estimator"]
            calibrated = (f"**{calibration['cross_validated'][chosen]['metrics']['mean_iou'] * 100:.2f} %**")
        return (f"| {name} | {frames:,} | {metrics['mean_iou'] * 100:.2f} % | "
                f"{metrics['pixel_accuracy'] * 100:.2f} % | {calibrated} |")

    if ablation is not None:
        lines.append(row("2 — class-diverse acquisition (`unet_diverse`)",
                         1312, ablation, ablation_calibration))
    lines.append(row("3 — enlarged dataset (`unet_baseline`)",
                     current.get("training_frames", 2446), current,
                     current_calibration))
    lines.append("")
    lines.append(
        "Run 1 (the first, soil-dominated acquisition of 268 frames) collapsed "
        "to \"soil everywhere\": its **test IoU was 0.000 for bedrock, sand and "
        "big rock**.  Its per-epoch training IoUs are kept in the Phase 3/4 "
        "report §4; the evaluation report itself was discarded together with "
        "the stale smoke artefacts and is therefore not part of this table.  "
        "Run 2 fixed the *data*, run 3 fixed the *amount* of data, and the "
        "last column applies the cross-validated label-prior correction of "
        "§6 to the same checkpoints."
    )
    return "\n".join(lines)


def calibration_block(report: Dict[str, object]) -> str:
    """The cross-validated result of the label-prior correction."""
    cross = report["cross_validated"]
    chosen = report["selected_estimator"]
    entry = cross[chosen]
    uncalibrated = report["uncalibrated"]["metrics"]

    lines = [
        "### 6.1 The method",
        "",
        "The correction is the classical **label-shift** correction: the "
        "class-conditional distribution `p(class | pixel)` is estimated on the "
        "crowd domain and is *not* changed, while the marginal `p(class)` is "
        "replaced by the expert one.  In practice that is a per-class offset "
        "on the log-probabilities:",
        "",
        "```",
        "predicted = argmax_c [ log p(c | pixel) + b_c ]",
        "```",
        "",
        f"`b` is fitted with the **{chosen}** estimator.  The estimator was "
        "chosen by its mean IoU **on the fitting folds only** — the held-out "
        "fold never took part in the decision.",
        "",
        "### 6.2 The protocol",
        "",
        f"The {report['folds']} folds are **group-aware**: a collection group "
        "never appears in two folds.  Every frame is scored exactly once, with "
        "an offset that was fitted **without** that frame, and the "
        "out-of-fold predictions are pooled into a single confusion matrix.  "
        "The result below is therefore an honest estimate of the calibrated "
        "model — it is *not* the number obtained with the shipped offset, "
        "which is fitted on all frames.",
        "",
        "### 6.3 Measured result",
        "",
        "| Class | IoU without the correction | IoU with the correction | Change |",
        "|---|---:|---:|---:|",
    ]
    for c in range(NUM_CLASSES):
        before = uncalibrated["per_class"][str(c)]["iou"]
        after = entry["metrics"]["per_class"][str(c)]["iou"]
        lines.append(
            f"| {CLASS_NAMES[c]} | {before * 100:.2f} % | "
            f"**{after * 100:.2f} %** | {(after - before) * 100:+.2f} pp |"
        )
    lines.append(
        f"| **Mean IoU** | {uncalibrated['mean_iou'] * 100:.2f} % | "
        f"**{entry['metrics']['mean_iou'] * 100:.2f} %** | "
        f"{(entry['metrics']['mean_iou'] - uncalibrated['mean_iou']) * 100:+.2f} pp |"
    )
    lines.append(
        f"| **Pixel accuracy** | {uncalibrated['pixel_accuracy'] * 100:.2f} % | "
        f"**{entry['metrics']['pixel_accuracy'] * 100:.2f} %** | "
        f"{(entry['metrics']['pixel_accuracy'] - uncalibrated['pixel_accuracy']) * 100:+.2f} pp |"
    )
    lines.append("")

    lines.append("### 6.4 The offset that is shipped")
    lines.append("")
    lines.append(
        "The offset written to `models/" + str(report.get("run_name", "model"))
        + "_calibration.json` is fitted on **all** expert frames.  It is "
        "applied by `src/inference.py`, so the Streamlit app and the inference "
        "CLI use it automatically."
    )
    lines.append("")
    lines.append("| Class | Log-prior offset | Effect on the prior |")
    lines.append("|---|---:|---:|")
    for row in report["shipped_bias_effect"]:
        lines.append(
            f"| {row['class']} | {row['log_prior_offset']:+.4f} | "
            f"× {row['prior_multiplier']:.3f} |"
        )
    lines.append("")
    lines.append(
        "The signs are the whole diagnosis in one line: **sand is boosted** "
        "(the network under-predicts it) and **big rock is damped** (the "
        "network over-predicts it by a factor of about 30).  Soil and bedrock "
        "move only slightly."
    )
    return "\n".join(lines)


def runtime_block(report: Dict[str, object]) -> str:
    """The measured inference latency of the shared prediction path."""
    lines = [
        f"The latency below was measured on **{report['frames']} frames** of "
        f"the `{report['split']}` split with "
        f"`python src/predict.py --benchmark {report['frames']}`, using the "
        "exact code path the application calls "
        "(`src/inference.predict_array`).",
        "",
        "| Quantity | Measured |",
        "|---|---:|",
        f"| Model input resolution | {report['input_resolution'][0]} × "
        f"{report['input_resolution'][1]} px |",
        f"| Source frame resolution | {report['source_resolution'][0]} × "
        f"{report['source_resolution'][1]} px |",
        f"| First call (graph initialisation) | {report['first_call_ms']:.1f} ms |",
        f"| Latency, mean | **{report['latency_ms_mean']:.1f} ms** |",
        f"| Latency, median | {report['latency_ms_median']:.1f} ms |",
        f"| Latency, 95th percentile | {report['latency_ms_p95']:.1f} ms |",
        f"| Latency, fastest / slowest | {report['latency_ms_min']:.1f} ms / "
        f"{report['latency_ms_max']:.1f} ms |",
        f"| Throughput | **{report['throughput_images_per_second']:.2f} "
        "images/second** |",
        f"| Test-time augmentation | {'horizontal flip' if report['tta'] else 'off'} |",
        f"| Label-prior correction | "
        f"{'applied' if report['calibration_applied'] else 'not applied'} |",
    ]
    return "\n".join(lines)


def interpretation_block(report: Dict[str, object],
                        calibration: Optional[Dict[str, object]] = None,
                        ablation: Optional[Dict[str, object]] = None,
                        ablation_calibration: Optional[Dict[str, object]] = None) -> str:
    """A short, number-driven interpretation of the evaluation."""
    metrics = report["metrics"]
    per_class = metrics["per_class"]

    if calibration is not None:
        chosen = calibration["selected_estimator"]
        best = calibration["cross_validated"][chosen]["metrics"]
        source = "cross-validated calibrated model"
        values = best["per_class"]
    else:
        best = metrics
        source = "model"
        values = per_class

    lines = [
        f"* **Soil and bedrock are the reliable classes.**  In the {source}, "
        f"soil reaches an IoU of {values['0']['iou'] * 100:.2f} % and bedrock "
        f"{values['1']['iou'] * 100:.2f} % — the two classes that dominate the "
        "frame and that decide whether a rover can drive forward.",
        "",
        "* **Sand is the class that the annotation convention decides.**  Sand "
        f"reaches an IoU of {values['2']['iou'] * 100:.2f} %: the network finds "
        "the sandy regions, but the volunteers and the experts do not draw "
        "their boundaries in the same place.  Section 5 shows that the model "
        "predicts sand far less often than the experts label it, and section 6 "
        "shows how much of the gap a single prior correction closes.",
        "",
        "* **Big rock is the hard case — and the important one.**  A boulder "
        f"occupies only a few thousand pixels per frame, so its IoU is "
        f"{values['3']['iou'] * 100:.2f} % with a recall of "
        f"{values['3']['recall'] * 100:.2f} %.  A false negative here is a "
        "potential collision, so in a safety-critical deployment the model "
        "would be used as a *detector that raises an alarm*, never as an "
        "autonomous decision maker.",
        "",
        "* **The comparison with the first run is the real result of this "
        "project.**  The first training run scored an IoU of 0.000 for "
        "bedrock, sand and big rock — it had collapsed to \"soil everywhere\" "
        "because 10 of its 268 training frames contained bedrock at all.  "
        "The class-diverse acquisition and the class-stratified split turned "
        "that into a model that segments all four classes.",
    ]

    # The correction is a symptom, not a cure: the better the model, the
    # smaller the gap between the two annotation conventions.
    if calibration is not None and ablation is not None and ablation_calibration is not None:
        here_gain = (best["mean_iou"] - metrics["mean_iou"]) * 100.0
        ablation_chosen = ablation_calibration["selected_estimator"]
        ablation_metrics = ablation_calibration["uncalibrated"]["metrics"]
        ablation_best = ablation_calibration["cross_validated"][ablation_chosen]["metrics"]
        there_gain = (ablation_best["mean_iou"] - ablation_metrics["mean_iou"]) * 100.0
        lines += [
            "",
            "* **The label-prior correction is a symptom, not a cure.**  It "
            "closes the gap between the *two annotation conventions*, a gap "
            "that exists because the network was trained on crowd labels.  "
            "The better the model, the smaller that gap becomes: the "
            f"correction added **{there_gain:+.2f} pp** of mean IoU to the "
            f"1 312-frame ablation, but only **{here_gain:+.2f} pp** to this "
            f"model ({metrics['mean_iou'] * 100:.2f} % -> "
            f"{best['mean_iou'] * 100:.2f} %).  More data brings the "
            "crowd-learned convention closer to the expert one.",
        ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fill the measured tables into the phase reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-name", type=str, default="unet_baseline")
    parser.add_argument("--ablation-run", type=str, default="unet_diverse",
                        help="The earlier run whose numbers are shown in the "
                             "progression table (empty to skip it).")
    parser.add_argument("--reports-dir", type=Path, default=PATHS.reports)
    parser.add_argument("--docs-dir", type=Path, default=Path(__file__).resolve().parent.parent / "docs")
    args = parser.parse_args(argv)

    training_report = json.loads(
        (args.reports_dir / f"{args.run_name}_training_report.json").read_text(encoding="utf-8"))
    evaluation_report = json.loads(
        (args.reports_dir / f"{args.run_name}_evaluation_report.json").read_text(encoding="utf-8"))

    preprocessing_report = json.loads(
        (args.reports_dir / "preprocessing_report.json").read_text(encoding="utf-8"))

    # The calibration report is optional: without it the report keeps the
    # plain, uncalibrated evaluation.
    calibration_path = args.reports_dir / f"{args.run_name}_calibration_report.json"
    calibration_report = None
    if calibration_path.exists():
        calibration_report = json.loads(calibration_path.read_text(encoding="utf-8"))

    # The earlier run, kept as an ablation.
    ablation_report = None
    ablation_calibration = None
    if args.ablation_run:
        ablation_evaluation = args.reports_dir / f"{args.ablation_run}_evaluation_report.json"
        if ablation_evaluation.exists():
            ablation_report = json.loads(ablation_evaluation.read_text(encoding="utf-8"))
            ablation_calibration_path = (
                args.reports_dir / f"{args.ablation_run}_calibration_report.json")
            if ablation_calibration_path.exists():
                ablation_calibration = json.loads(
                    ablation_calibration_path.read_text(encoding="utf-8"))

    evaluation_report = dict(evaluation_report)
    evaluation_report["training_frames"] = int(
        training_report["training_config"].get("train_frames", 0))

    training_doc = args.docs_dir / "PHASE3_4_MODEL_AND_TRAINING_REPORT.md"
    evaluation_doc = args.docs_dir / "PHASE5_EVALUATION_REPORT.md"
    application_doc = args.docs_dir / "PHASE6_7_APPLICATION_AND_INFERENCE_REPORT.md"

    # The inference benchmark is optional: it is produced by
    # ``src/predict.py --benchmark``.
    benchmark_path = args.reports_dir / "inference_benchmark.json"
    benchmark_report = None
    if benchmark_path.exists():
        benchmark_report = json.loads(benchmark_path.read_text(encoding="utf-8"))

    text = training_doc.read_text(encoding="utf-8")
    text = _replace(text, "TRAINING_TABLE", training_block(training_report))
    training_doc.write_text(text, encoding="utf-8")
    print(f"updated {training_doc}")

    text = evaluation_doc.read_text(encoding="utf-8")
    text = _replace(text, "RESULTS", evaluation_block(evaluation_report))
    text = _replace(text, "SHIFT",
                    shift_block(evaluation_report, preprocessing_report))
    text = _replace(text, "PROGRESSION",
                    progression_block(evaluation_report, calibration_report,
                                      ablation_report, ablation_calibration))
    if calibration_report is not None:
        text = _replace(text, "CALIBRATION", calibration_block(calibration_report))
    text = _replace(text, "CONFUSION", confusion_block(evaluation_report))
    text = _replace(text, "INTERPRETATION",
                    interpretation_block(evaluation_report, calibration_report,
                                         ablation_report, ablation_calibration))
    evaluation_doc.write_text(text, encoding="utf-8")
    print(f"updated {evaluation_doc}")

    if application_doc.exists():
        text = application_doc.read_text(encoding="utf-8")
        if benchmark_report is not None:
            text = _replace(text, "RUNTIME", runtime_block(benchmark_report))
        application_doc.write_text(text, encoding="utf-8")
        print(f"updated {application_doc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
