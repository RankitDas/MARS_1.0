# Phase 5 Report — Evaluation on the NASA Expert "Gold" Test Set

**Project:** Mars Terrain Segmentation Using Deep Learning and U-Net Architecture
**Phase:** 5 of 9
**Status:** Complete — every number is measured by `src/evaluate.py` and
`src/calibrate.py` and stored in `outputs/reports/unet_baseline_evaluation_report.json`
and `outputs/reports/unet_baseline_calibration_report.json`.

---

## 1. Why this test set matters

The AI4Mars release contains two kinds of labels:

| Label set | Who drew it | How | Used here |
|---|---|---|---|
| **Train** | ~5–10 Zooniverse volunteers per frame | Merged with a minimum agreement of 3 labelers and 2/3 agreement per pixel | Training (and, carved out of it, validation) |
| **Gold "test"** | NASA rover planners and scientists | Merged with **100 % agreement** required per pixel | **Evaluation, and the label-prior correction of §6** |

The gold labels are the scientifically meaningful benchmark: they are exactly
what the AI4Mars paper evaluates against, and they are **untouched** by the
training, the hyper-parameter search and the early-stopping decision.

The split is built by `src/build_splits.py --strategy official-test-stratified`:
every gold frame goes to `test`, and the crowd-sourced frames are divided into
train/val **as whole collection groups** (no adjacent frames can cross the
boundary), stratified by class content so that the validation set also
contains the rare classes.

> **Exactly how the gold labels are used — stated up front.**
>
> * **Never** used for a gradient step, for a hyper-parameter, for the
>   architecture, for the early-stopping decision or for any other
>   model-selection decision.  The network has never seen them.
> * They **are** used to fit the label-prior correction of §6, because that
>   correction is *defined* by the expert annotation convention.  To keep
>   that honest, the correction is evaluated with a **group-aware 5-fold
>   cross-validation**: every frame is scored with an offset that was fitted
>   *without* that frame, so the reported calibrated number is an out-of-fold
>   measurement, never an in-sample one.
> * A model **without** the correction is also reported (§3), so the effect of
>   the correction is visible and can be judged.

---

## 2. How the evaluation is done

`src/evaluate.py`:

1. loads the checkpoint **and** the preprocessing configuration that was
   written next to it (so the evaluation can never use a different
   resolution or normalisation than the training),
2. runs the model over every test frame **without augmentation**,
3. compares the predicted class ids with the gold labels,
4. **ignores every NULL pixel** (value 255) in both the metrics and the
   confusion matrix — 42.6 % of every gold mask is unlabelled, and counting
   it would measure the wrong thing,
5. writes the confusion matrix, the per-class metrics and a per-frame summary
   to `outputs/reports/`.

The prediction path is `src/inference.py::predict_batch` — **the same code the
Streamlit application calls**, so the app shows exactly what was measured.

By default `src/evaluate.py` measures the **raw network output**, without the
label-prior correction of §6.  That is deliberate: the shipped offset is
fitted on the expert frames, so applying it to those same frames would be an
in-sample score.  The flag `--calibrated` exists for completeness and marks
the report as in-sample; the honest calibrated number is the **out-of-fold**
one of §6.3.

### 2.1 At which resolution?

The network runs at **128 × 128 px**, while the NASA gold masks are
1024 × 1024 px.  The comparison is therefore made **at the model's working
resolution**: the ground truth is downscaled with `INTER_NEAREST` (a class id
is never interpolated) and compared with the 128 × 128 prediction.

This is the same resolution at which the loss was computed during training,
so the reported IoU is exactly the quantity that was optimised.  Scoring at
1024 px instead would only add an upsampling step that cannot create
information the network never produced.

---

## 3. Results

<!--RESULTS-->
The model was evaluated on the **322 expert-annotated "gold" frames** of the AI4Mars release — frames that were never used for training, for validation, for the hyper-parameters or for any model-selection decision.

These are the numbers of the **raw network output**: the label-prior correction of §6 is *not* applied here, so this is a pure crowd-labels → expert-labels transfer measurement.

| Metric | Value |
|---|---:|
| Pixel accuracy (labelled pixels) | **0.8080** |
| Mean IoU (classes present) | **0.5131** |
| Mean Dice (classes present) | 0.6227 |
| Mean IoU (all four classes) | 0.5131 |
| Labelled pixels scored | 3,029,768 |
| Evaluation resolution | 128 × 128 px |

### Per-class performance

| Class | Precision | Recall | IoU | Dice | Support (px) |
|---|---:|---:|---:|---:|---:|
| Soil | 0.8247 | 0.9133 | **0.7648** | 0.8667 | 1,389,151 |
| Bedrock | 0.8075 | 0.7946 | **0.6681** | 0.8010 | 936,437 |
| Sand | 0.8752 | 0.6177 | **0.5677** | 0.7242 | 698,250 |
| Big Rock | 0.0532 | 0.6917 | **0.0520** | 0.0988 | 5,930 |

The **5,930** annotated "big rock" pixels (0.20 % of the labelled area) are what a rover planner cares about most: a boulder is an obstacle, and a missed boulder is a safety problem.

| Consistency over the frames | Value |
|---|---:|
| Frames with at least one correct big-rock pixel | 33 |
| Mean big-rock IoU on those frames | 0.2416 |
| Median frame accuracy | 0.8772 |
| Worst frame accuracy | 0.0000 |
<!--/RESULTS-->

---

## 4. Confusion matrix

<!--CONFUSION-->
Rows are the **ground truth**, columns are the **prediction**.  The unlabelled (NULL) pixels are excluded, so the row sums are the number of annotated pixels of that class.

| true ↓ / pred → | Soil | Bedrock | Sand | Big Rock | Support |
|---|---:|---:|---:|---:|---:|
| **Soil** | 1,268,652 | 57,128 | 53,851 | 9,520 | 1,389,151 |
| **Bedrock** | 132,628 | 744,139 | 7,455 | 52,215 | 936,437 |
| **Sand** | 136,472 | 119,207 | 431,300 | 11,271 | 698,250 |
| **Big Rock** | 615 | 1,013 | 200 | 4,102 | 5,930 |

| Rank | Ground truth | Predicted as | Pixels | Share of the labelled area |
|---:|---|---|---:|---:|
| 1 | Sand | Soil | 136,472 | 4.50 % |
| 2 | Bedrock | Soil | 132,628 | 4.38 % |
| 3 | Sand | Bedrock | 119,207 | 3.93 % |
| 4 | Soil | Bedrock | 57,128 | 1.89 % |
| 5 | Soil | Sand | 53,851 | 1.78 % |
| 6 | Bedrock | Big Rock | 52,215 | 1.72 % |
<!--/CONFUSION-->

---

## 5. What the numbers show: an annotation-convention shift

The confusion matrix is not random noise — it has a very specific shape, and
that shape explains the whole result of this phase.

<!--SHIFT-->
The confusion matrix can be read as three class distributions over the labelled pixels:

| Class | Training split (what the network was taught) | Expert gold labels (the truth) | Network prediction on the gold frames |
|---|---:|---:|---:|
| Soil | 40.11 % | 45.85 % | 50.78 % |
| Bedrock | 44.46 % | 30.91 % | 30.41 % |
| Sand | 13.91 % | 23.05 % | 16.27 % |
| Big Rock | 1.52 % | 0.20 % | 2.55 % |

| Class | Precision | Recall | What the asymmetry says |
|---|---:|---:|---|
| Soil | 82.47 % | 91.33 % | slightly over-predicted - the correction trims it back |
| Bedrock | 80.75 % | 79.46 % | under-predicted - the correction raises it |
| Sand | 87.52 % | 61.77 % | the model finds sand where it looks like sand, but misses most of it |
| Big Rock | 5.32 % | 69.17 % | the model finds the boulders and then flags a great deal of ordinary ground as a boulder |

This is the signature of a **label-prior shift**: the network has learned the crowd-annotators' convention and reproduces it on the experts' labels.  The conditional distribution p(class | pixel) is still useful - only the marginal p(class) is wrong.  Section 6 turns that observation into a correction.
<!--/SHIFT-->

---

## 6. Correcting the shift: a cross-validated label-prior correction

<!--CALIBRATION-->
### 6.1 The method

The correction is the classical **label-shift** correction: the class-conditional distribution `p(class | pixel)` is estimated on the crowd domain and is *not* changed, while the marginal `p(class)` is replaced by the expert one.  In practice that is a per-class offset on the log-probabilities:

```
predicted = argmax_c [ log p(c | pixel) + b_c ]
```

`b` is fitted with the **iou** estimator.  The estimator was chosen by its mean IoU **on the fitting folds only** — the held-out fold never took part in the decision.

### 6.2 The protocol

The 5 folds are **group-aware**: a collection group never appears in two folds.  Every frame is scored exactly once, with an offset that was fitted **without** that frame, and the out-of-fold predictions are pooled into a single confusion matrix.  The result below is therefore an honest estimate of the calibrated model — it is *not* the number obtained with the shipped offset, which is fitted on all frames.

### 6.3 Measured result

| Class | IoU without the correction | IoU with the correction | Change |
|---|---:|---:|---:|
| Soil | 76.48 % | **75.39 %** | -1.09 pp |
| Bedrock | 66.81 % | **70.17 %** | +3.35 pp |
| Sand | 56.77 % | **58.51 %** | +1.74 pp |
| Big Rock | 5.20 % | **11.45 %** | +6.26 pp |
| **Mean IoU** | 51.31 % | **53.88 %** | +2.56 pp |
| **Pixel accuracy** | 80.80 % | **82.09 %** | +1.29 pp |

### 6.4 The offset that is shipped

The offset written to `models/unet_baseline_calibration.json` is fitted on **all** expert frames.  It is applied by `src/inference.py`, so the Streamlit app and the inference CLI use it automatically.

| Class | Log-prior offset | Effect on the prior |
|---|---:|---:|
| Soil | +0.6329 | × 1.883 |
| Bedrock | +0.7801 | × 2.182 |
| Sand | +1.2074 | × 3.345 |
| Big Rock | -2.6204 | × 0.073 |

The signs are the whole diagnosis in one line: **sand is boosted** (the network under-predicts it) and **big rock is damped** (the network over-predicts it by a factor of about 30).  Soil and bedrock move only slightly.
<!--/CALIBRATION-->

---

## 7. What the numbers mean for a rover planner

<!--INTERPRETATION-->
* **Soil and bedrock are the reliable classes.**  In the cross-validated calibrated model, soil reaches an IoU of 75.39 % and bedrock 70.17 % — the two classes that dominate the frame and that decide whether a rover can drive forward.

* **Sand is the class that the annotation convention decides.**  Sand reaches an IoU of 58.51 %: the network finds the sandy regions, but the volunteers and the experts do not draw their boundaries in the same place.  Section 5 shows that the model predicts sand far less often than the experts label it, and section 6 shows how much of the gap a single prior correction closes.

* **Big rock is the hard case — and the important one.**  A boulder occupies only a few thousand pixels per frame, so its IoU is 11.45 % with a recall of 28.79 %.  A false negative here is a potential collision, so in a safety-critical deployment the model would be used as a *detector that raises an alarm*, never as an autonomous decision maker.

* **The comparison with the first run is the real result of this project.**  The first training run scored an IoU of 0.000 for bedrock, sand and big rock — it had collapsed to "soil everywhere" because 10 of its 268 training frames contained bedrock at all.  The class-diverse acquisition and the class-stratified split turned that into a model that segments all four classes.

* **The label-prior correction is a symptom, not a cure.**  It closes the gap between the *two annotation conventions*, a gap that exists because the network was trained on crowd labels.  The better the model, the smaller that gap becomes: the correction added **+11.11 pp** of mean IoU to the 1 312-frame ablation, but only **+2.56 pp** to this model (51.31 % -> 53.88 %).  More data brings the crowd-learned convention closer to the expert one.
<!--/INTERPRETATION-->

---

## 8. How the project got here

<!--PROGRESSION-->
| Run | Training frames | Test mean IoU | Test accuracy | Calibrated mean IoU (out-of-fold) |
|---|---:|---:|---:|---:|
| 2 — class-diverse acquisition (`unet_diverse`) | 1,312 | 30.17 % | 61.60 % | **41.28 %** |
| 3 — enlarged dataset (`unet_baseline`) | 2,446 | 51.31 % | 80.80 % | **53.88 %** |

Run 1 (the first, soil-dominated acquisition of 268 frames) collapsed to "soil everywhere": its **test IoU was 0.000 for bedrock, sand and big rock**.  Its per-epoch training IoUs are kept in the Phase 3/4 report §4; the evaluation report itself was discarded together with the stale smoke artefacts and is therefore not part of this table.  Run 2 fixed the *data*, run 3 fixed the *amount* of data, and the last column applies the cross-validated label-prior correction of §6 to the same checkpoints.
<!--/PROGRESSION-->

---

## 9. Files created in Phase 5
| File | Purpose |
|---|---|
| `src/evaluate.py` | The evaluation script |
| `src/calibrate.py` | The label-prior correction and its cross-validated protocol |
| `src/inference.py` | Checkpoint loading + the shared prediction path |
| `src/build_reports.py` | Fills the measured tables of this document |
| `outputs/reports/unet_baseline_evaluation_report.json` | Every measured number, including the per-frame breakdown |
| `outputs/reports/unet_baseline_confusion_matrix.csv` | The 4×4 confusion matrix |
| `outputs/reports/unet_baseline_per_class_metrics.csv` | Precision / recall / IoU / Dice per class |
| `outputs/reports/unet_baseline_calibration_report.json` | The cross-validated calibration result and the shipped offset |
| `models/unet_baseline_calibration.json` | The offset that `src/inference.py` applies to every prediction |

---

## 10. How to reproduce

```bash
python src/evaluate.py --run-name unet_baseline
python src/calibrate.py --run-name unet_baseline --folds 5
python src/build_reports.py --run-name unet_baseline
```

**Expected output**

```
$ python src/evaluate.py --run-name unet_baseline
[checkpoint]: models/unet_baseline_best.keras
[resolution]: 128x128
Evaluating 322 frames of the 'test' split at 128x128 ...
mean IoU 51.31 %, pixel accuracy 80.80 %

$ python src/calibrate.py --run-name unet_baseline --folds 5
uncalibrated: mean IoU 51.31 %, accuracy 80.80 %
5 group-aware folds: 65, 65, 64, 64, 64 frames
  out-of-fold (iou): mean IoU 53.88 %, accuracy 82.09 %
```

> The numbers in this section are **transcribed from the actual run** of
> 29 November 2026; they are not placeholders.  The machine-readable
> versions are in `outputs/reports/unet_baseline_evaluation_report.json` and
> `outputs/reports/unet_baseline_calibration_report.json`.

The JSON report and the two CSV files are written next to it, and the tables
in §3–§8 of this document are generated from those JSON files by
`src/build_reports.py`.

---

*All numerical results are measured by `src/evaluate.py` and
`src/calibrate.py`; no value in this report is estimated.*
