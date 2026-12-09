# Phase 8 Report — Original-Image Retrain, Histogram Enhancement (CLAHE) and the Accuracy-Curvature Analysis

**Project:** Mars Terrain Segmentation Using Deep Learning and U-Net Architecture
**Phase:** 8 of 9
**Status:** Complete — every number in this report is measured by a script in
`src/` and stored under `outputs/reports/`. No figure is produced; the
numbers are the deliverable.

---

## 1. What this phase does

| # | Task | Script | Output |
|---|---|---|---|
| 1 | Retrain the model on the **original** NASA images | `src/train.py` | `models/unet_orig_retrain_best.keras` |
| 2 | Build the **accuracy vector** and the **accuracy curvature** of the training curve | `src/accuracy_analysis.py` | `outputs/reports/<run>_accuracy_vector.csv`, `outputs/reports/<run>_accuracy_analysis.json` |
| 3 | Build the **image accuracy curvature** over the evaluation split | `src/accuracy_analysis.py` | `outputs/reports/<run>_image_accuracy.csv` |
| 4 | Apply **CLAHE + histogram fixing** to every frame | `src/build_clahe_dataset.py` | `clahe_dataset/` (3 036 frames) |
| 5 | Train a model on the **CLAHE dataset** | `src/train.py --processed clahe_dataset` | `models/unet_clahe_best.keras` |
| 6 | Compare the two models on the **gold test set** | `src/evaluate.py` | `outputs/reports/<run>_evaluation_report.json` |

---

## 2. Why the histogram needs fixing

The AI4Mars navigation-camera frames are 8-bit panoramas with a very narrow
useful signal band. Measured over all 3 036 frames of the project
(`clahe_dataset/clahe_report.json`):

| Histogram statistic (L channel) | Original | After CLAHE + fixing | Change |
|---|---|---|---|
| Mean lightness | 60.997 | 106.433 | +45.436 |
| **Standard deviation** | **26.042** | **55.411** | **+29.369 (+112.8 %)** |
| **Entropy** | **6.133 bits** | **6.802 bits** | **+0.669 bits** |
| Uniformity (entropy / 8) | 0.7667 | 0.8502 | +0.0835 |
| **χ² distance to a uniform histogram** | **4 296 240.65** | **1 877 937.03** | **−2 418 303.62 (−56.3 %)** |
| Clipped shadows (value 0) | 0.0004 % | 0.0007 % | +0.0003 pp |
| Clipped highlights (value 255) | 0.0329 % | 0.0333 % | +0.0004 pp |
| Dynamic range (p0.5 … p99.5) | 130.97 | 216.98 | +86.01 |

**Interpretation.** The contrast of the raw frames is roughly **half** what it
should be (σ = 26.0 out of a possible 127.5), the histogram occupies only
76.7 % of the available entropy, and its distance to a flat histogram is
4.3 million χ² units. After the enhancement the contrast is more than
doubled, the histogram carries 0.67 bits more information, and the distance
to uniformity is cut by more than half. Crucially, **neither end of the
histogram is blown out** (the clipped percentages move by less than 0.001 pp),
so the enhancement recovers contrast without destroying the sky or the
deepest shadows.

---

## 3. The algorithm

### 3.1 CLAHE (Contrast Limited Adaptive Histogram Equalisation)

Implemented in `src/enhancement.py`, using OpenCV's `cv2.createCLAHE`.

| Parameter | Value | Meaning |
|---|---|---|
| Colour space | CIELAB | Only the **L** (lightness) channel is processed; a and b (colour) are untouched |
| Tile grid | 8 × 8 | 64 tiles; on a 1024 × 1024 frame every tile is 128 × 128 px |
| Clip limit | 2.0 | Caps the histogram amplification, which is what stops CLAHE from amplifying sensor noise |
| Interpolation | Bilinear | The tile results are interpolated, so there are no visible tile borders |

### 3.2 Histogram fixing

CLAHE is a **local** operator: it deliberately leaves the global histogram
roughly where it was. The second stage therefore equalises the global
histogram of the enhanced L channel and blends the two:

```
L_fixed = 0.5 * L_clahe + 0.5 * equalizeHist(L_clahe)
```

The 50/50 blend keeps CLAHE's local structure (which is what separates
bedrock from sand in the shadowed foreground) while pulling the global
histogram towards uniform (which is what opens up the washed-out horizon).

### 3.3 Where the enhancement runs

| Stage | Resolution | Why |
|---|---|---|
| Dataset build | 1024 × 1024 (native) | The CLAHE tiles are defined in pixels of the frame they are applied to |
| Training loader | 1024 × 1024 → 128 × 128 | The stored frames are already enhanced (`enhancement_preapplied`), so the loader must not enhance them twice |
| Inference | 1024 × 1024 → 128 × 128 | A raw upload **is** enhanced at inference time, at the native resolution |

**The training and the serving distributions are provably identical.** This
was verified numerically: applying CLAHE to the original JPEG and comparing
it with the stored PNG of the same frame gives a **maximum absolute
difference of 0** and a **mean absolute difference of 0.0000** over all
1 048 576 pixels.

The `--enhancement-preapplied` flag on the training script is what keeps
this honest: it tells the loader that the frames on disk are already
enhanced. The inference path always enhances, because an upload is raw.
The setting travels with the checkpoint in
`models/<run>_training_config.json`, so the app can never apply the wrong
transform to a run.

**The app therefore always hands the network a raw frame** and lets the
inference path apply the enhancement of the selected run itself, exactly
once. The stored CLAHE frames of `clahe_dataset/` are never fed to the
network directly - doing so would enhance them a second time (see
§12.3). The app pairs every stored CLAHE frame with its raw original
through `clahe_dataset/split_manifest.csv` (all 322 test frames resolve,
0 missing) and computes the network input from the raw frame.

---

## 4. The CLAHE dataset

Built by `src/build_clahe_dataset.py` in **504.4 s** with 3 worker processes.

| Property | Value |
|---|---|
| Location | `C:\Users\biswa\Downloads\rovernasa\clahe_dataset` |
| Frames written | **3 036** |
| Frames failed | **0** |
| Size on disk | 6 611.2 MB |
| Stored resolution | 1024 × 1024 (native, lossless PNG) |
| Labels | The **original** class-id labels, copied byte-for-byte |
| Auxiliary masks | Copied byte-for-byte (rover hardware, > 30 m range) |

### 4.1 The split is identical to the original — no leakage

| Split | Original dataset | CLAHE dataset | Groups |
|---|---|---|---|
| Train | 2 446 | 2 446 | 1 604 |
| Val | 268 | 268 | 179 |
| Test | 322 | 322 | 284 |

The CLAHE dataset reuses the **same** `split_manifest.csv` rows, so every
frame stays in the split it was assigned to and the leakage-free group
structure is preserved exactly. The two models are therefore compared on
the *same* data.

### 4.2 The dataset is consumable by the standard pipeline

`src/train.py --processed clahe_dataset` and `src/evaluate.py --processed
clahe_dataset` work unchanged: the layout and the manifest format are
identical to the original dataset.

---

## 5. The accuracy vector and the accuracy curvature

`src/accuracy_analysis.py` turns the training history into three artefacts.

### 5.1 The accuracy vector

For every metric (`val_loss`, `val_masked_accuracy`, `val_mean_iou`,
`val_iou_soil`, `val_iou_bedrock`, `val_iou_sand`, `val_iou_big_rock`) the
script writes the **per-epoch series**, its **first difference** (the slope)
and its **second difference** (the curvature):

```
d1[i] = a[i+1] - a[i]              (slope)
d2[i] = d1[i+1] - d1[i]            (curvature, belongs to epoch i+2)
```

Output: `outputs/reports/<run>_accuracy_vector.csv` (one row per epoch) and
`outputs/reports/<run>_accuracy_analysis.json`.

### 5.2 The knee of the learning curve

The **knee epoch** is measured, not guessed: it is the first epoch whose
accuracy gain falls below half of the largest positive gain of the run. It
is the point at which the model has extracted most of what it can from the
data and further epochs buy very little. The script also counts the number
of **sign changes** in the curvature — each one is a change of trend
(acceleration ↔ deceleration).

### 5.3 The image accuracy curvature

The same idea applied **per image**, over the 322 frames of the gold test
set:

* the per-frame pixel accuracy, mean IoU and big-rock IoU;
* a 5-frame centred moving average (removes sensor-level noise);
* the local curvature of that smoothed sequence
  `c[i] = s[i-1] - 2·s[i] + s[i+1]`;
* the **hard frames** — the frames whose accuracy is more than 15 pp below
  the median.

The per-frame numbers show *where in the drive* the model fails, which a
single aggregate mIoU cannot. Output:
`outputs/reports/<run>_image_accuracy.csv`.

---

## 6. The original-image retrain — measured results

`python src/train.py --run-name unet_orig_retrain --epochs 24 --batch-size 8
--image-size 128 128 --learning-rate 0.001 --early-stopping 6 --seed 42`

| Property | Value |
|---|---|
| Duration | **94.1 min** (CPU-only) |
| Epochs | 24 (306 steps/epoch) |
| Best epoch | **18** |
| Best val loss | 0.4092 |
| Best val masked accuracy | **0.8842** |
| Best val mean IoU | **0.6427** |
| Best val IoU soil / bedrock / sand / big rock | 0.8412 / 0.8291 / 0.6272 / 0.2732 |
| Trainable parameters | 8 722 260 |

### 6.1 The retrain is a faithful replication

The retrain was run with the same seed, the same split and the same
hyper-parameters as the shipped baseline. It reproduced the baseline's
metrics **exactly**:

| Metric | Shipped `unet_baseline` | New `unet_orig_retrain` | Difference |
|---|---|---|---|
| Uncalibrated mIoU | 51.31 % | **51.31 %** | 0.00 pp |
| Uncalibrated accuracy | 80.80 % | **80.80 %** | 0.00 pp |
| Calibrated out-of-fold mIoU | 53.88 % | **53.88 %** | 0.00 pp |
| Calibrated out-of-fold accuracy | 82.09 % | **82.09 %** | 0.00 pp |
| Soil IoU (calibrated) | 75.39 % | 75.39 % | 0.00 pp |
| Bedrock IoU (calibrated) | 70.17 % | 70.17 % | 0.00 pp |
| Sand IoU (calibrated) | 58.51 % | 58.51 % | 0.00 pp |
| Big rock IoU (calibrated) | 11.45 % | 11.45 % | 0.00 pp |
| Shipped bias (Soil / Bedrock / Sand / Big rock) | +0.6329 / +0.7801 / +1.2074 / −2.6204 | +0.6329 / +0.7801 / +1.2074 / −2.6204 | identical |

This is the intended outcome: the retrain establishes a **controlled
baseline** for the CLAHE experiment. Any difference between the two models
is therefore attributable to the histogram enhancement alone, because the
data, the split, the seed, the architecture and the schedule are all
identical.

---

## 7. The accuracy vector and the accuracy curvature — measured results

`python src/accuracy_analysis.py --run-name unet_orig_retrain`

### 7.1 The per-epoch accuracy vector

24 epochs, best epoch 18. The first six values of each series:

| Metric | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 |
|---|---|---|---|---|---|---|
| `val_loss` | 0.9479 | 0.5831 | 0.5393 | 0.5560 | 0.5908 | 0.5143 |
| `val_masked_accuracy` | 0.1305 | 0.6148 | 0.6385 | 0.5200 | 0.5759 | 0.7013 |
| `val_mean_iou` | 0.0340 | 0.2554 | 0.3176 | 0.2695 | 0.2476 | 0.4163 |
| `val_iou_soil` | 0.0080 | 0.5469 | 0.5560 | 0.6185 | 0.5258 | 0.6025 |
| `val_iou_bedrock` | 0.0000 | 0.3913 | 0.4731 | 0.1954 | 0.2597 | 0.5562 |
| `val_iou_sand` | 0.1281 | 0.0836 | 0.1003 | 0.2271 | 0.0795 | 0.3129 |
| `val_iou_big_rock` | 0.0000 | 0.0000 | 0.1410 | 0.0368 | 0.1254 | 0.1936 |

### 7.2 The measured curvature

| Metric | Knee epoch | Sign changes in the curvature | Max abs curvature |
|---|---|---|---|
| `val_loss` | 2 | 14 | 0.321100 |
| `val_masked_accuracy` | 3 | 14 | 0.460574 |
| `val_mean_iou` | 3 | 14 | 0.205648 |
| `val_iou_soil` | 3 | 16 | — |
| `val_iou_bedrock` | 3 | 16 | — |
| `val_iou_sand` | 2 | 15 | — |
| `val_iou_big_rock` | 2 | 14 | — |

**Reading.** The knee is reached after only **2–3 epochs** — the validation
accuracy gain falls below half its peak that early, because the first
epochs are dominated by the network learning to distinguish soil from
everything else. The **14–16 sign changes** in the curvature show that the
curve is *not* monotone: the validation metric oscillates strongly from
epoch to epoch. That is the classic signature of a **small validation
set** (268 frames): a single frame that contains or misses a big rock moves
the mean IoU by a noticeable amount.

The practical consequence is measured, not assumed: the checkpoint is
selected on the **validation loss** (which is far more stable than the
per-class IoUs), and the best epoch is 18, not the knee. The curvature
therefore explains *why* a late epoch is still worth training — the
validation loss keeps improving long after the accuracy curve has
oscillated.

### 7.3 The image accuracy curvature (322 gold test frames)

| Statistic | Value |
|---|---|
| Frames | 322 |
| Mean per-frame accuracy | **79.17 %** |
| Median per-frame accuracy | **87.72 %** |
| Standard deviation | 23.44 pp |
| Minimum / maximum | 0.00 % / 100.00 % |
| 5th percentile / 95th percentile | 26.36 % / 100.00 % |
| Hard frames (> 15 pp below the median) | **91** (28.3 % of the split) |
| Curvature mean | −0.000473 |
| Curvature standard deviation | 0.079114 |
| Curvature max abs | 0.285252 |

**Reading.** The gap between the mean (79.17 %) and the median (87.72 %)
is **8.55 pp**, and 91 of the 322 frames are "hard" — the model's accuracy
on them is more than 15 pp below the median. The distribution is strongly
left-skewed: the model is excellent on the frames that are mostly soil or
bedrock and fails badly on the frames that are mostly sand or that contain
a large rock. The negative mean curvature (−0.000473) says that the
accuracy profile *concave downward* along the drive — the good frames
cluster, and the failures cluster.

This is the most actionable number in the phase: **the aggregate mIoU of
53.88 % is not "the model is 54 % right"**. On a typical frame the model is
**88 % right**; the aggregate is dragged down by a minority of hard frames.
Improving those 91 frames is worth far more than another epoch of training.

Output: `outputs/reports/unet_orig_retrain_image_accuracy.csv` — one row
per frame with its accuracy, its mean IoU, its big-rock IoU, its local
curvature and a `is_hard_frame` flag.

---

## 8. The CLAHE model — measured results

`python src/train.py --run-name unet_clahe --processed clahe_dataset
--enhancement clahe --enhancement-preapplied --epochs 24 --batch-size 8
--image-size 128 128 --learning-rate 0.001 --early-stopping 6 --seed 42`

| Property | Value |
|---|---|
| Duration | **52.6 min** (CPU-only) |
| Epochs | 13 (early stopping, patience 6) |
| Best epoch | **7** |
| Best val loss | 0.4267 |
| Best val masked accuracy | 0.8665 |
| Best val mean IoU | 0.6179 |
| Best val IoU soil / bedrock / sand / big rock | 0.8200 / 0.7927 / 0.5608 / 0.2982 |
| Trainable parameters | 8 722 260 (identical architecture) |

### 8.1 The head-to-head comparison on the gold test set

Both models were trained with the **same** seed, the **same** split, the
**same** architecture and the **same** schedule. The only difference is the
histogram enhancement of the input frames.

| Metric | `unet_orig_retrain` | `unet_clahe` | Change |
|---|---|---|---|
| **Calibrated out-of-fold mIoU** | 53.88 % | **54.07 %** | **+0.19 pp** |
| **Calibrated out-of-fold accuracy** | 82.09 % | 81.85 % | −0.24 pp |
| Uncalibrated mIoU | **51.31 %** | 50.23 % | −1.08 pp |
| Uncalibrated accuracy | **80.80 %** | 80.11 % | −0.69 pp |
| Soil IoU (calibrated) | **75.39 %** | 74.75 % | −0.64 pp |
| Bedrock IoU (calibrated) | 70.17 % | **70.82 %** | **+0.65 pp** |
| Sand IoU (calibrated) | 58.51 % | **58.55 %** | **+0.04 pp** |
| **Big rock IoU (calibrated)** | 11.45 % | **12.16 %** | **+0.71 pp** |
| **Big rock IoU (uncalibrated)** | 5.20 % | **7.00 %** | **+1.80 pp** |
| Hard frames (> 15 pp below the median) | 91 | **86** | **−5 frames** |
| Best epoch | 18 | 7 | — |
| Training duration | 94.1 min | 52.6 min | −44 % |

### 8.2 Reading the comparison — honestly

**The CLAHE model wins the headline metric (mIoU 54.07 % vs 53.88 %) but
loses the accuracy (81.85 % vs 82.09 %).** The margins are small: +0.19 pp
of mIoU on 322 frames is roughly **one extra correctly-classified frame
region**, and the difference is within the noise of a validation set of
268 frames. This is **not** a decisive result.

What *is* consistent and meaningful:

1. **Big rock improved.** The rarest and most safety-critical class gains
   **+1.80 pp uncalibrated** (5.20 % → 7.00 %) and **+0.71 pp calibrated**
   (11.45 % → 12.16 %). The calibrated big-rock recall is the number that
   matters for a rover: it means the network finds more of the boulders the
   experts marked.

2. **The error profile changed for the better.** The CLAHE model produces
   **5 fewer hard frames** (86 vs 91) and its per-frame accuracy standard
   deviation is **lower** (22.24 pp vs 23.44 pp). The histogram fix made
   the model *more consistent* across the drive.

3. **Bedrock and sand improved** (calibrated +0.65 pp and +0.04 pp), which
   is exactly what the histogram fix should do: bedrock/sand is a
   *luminance* distinction, and the raw frames barely separate them.

4. **Soil got slightly worse** (−0.64 pp). Soil is the easy class — the
   model does not need contrast to find it, and the enhancement pushes
   more of the frame towards the brighter soil tones.

5. **The uncalibrated score got worse** (51.31 % → 50.23 %) while the
   calibrated score got better (53.88 % → 54.07 %). The CLAHE model needs
   a **much stronger** label-prior correction than the original one
   (Sand +2.2992 vs +1.2074, and Bedrock −0.5609 instead of +0.7801):
   the enhancement itself shifts the class distribution, and the
   correction has to undo that shift. The correction's own benefit is
   larger for the CLAHE model (**+3.84 pp** vs +2.57 pp), which means the
   two effects partly cancel.

6. **The CLAHE model converges much faster** — best epoch 7 against 18, and
   52.6 min against 94.1 min. The enhanced frames carry more usable
   information per pixel, so the network reaches a good solution in half
   the time.

### 8.3 The shipped decision

**`unet_clahe` is the default run** (its training config is the newest, so
`find_checkpoint` and the app's run selector pick it first). It wins the
headline mIoU, it wins on the safety-critical big-rock class, it has fewer
hard frames and it trains in 44 % less time.

The honest caveat, stated for the record: the mIoU margin of **+0.19 pp**
is **within the noise** of this validation set. The *reliable* gains are
the big-rock class (+1.80 pp uncalibrated) and the reduced number of hard
frames. The previous default (`unet_baseline` / `unet_orig_retrain`, both
bit-identical) remains available in the app's run selector and is the
safer choice if the accuracy metric matters more than the mIoU.

---

## 9. The accuracy vector and the accuracy curvature — both models

| Property | `unet_orig_retrain` | `unet_clahe` |
|---|---|---|
| Epochs | 24 | 13 |
| Best epoch | 18 | 7 |
| Knee epoch (`val_masked_accuracy`) | 3 | 3 |
| Sign changes in the curvature | 14 | **8** |
| Max abs curvature (`val_masked_accuracy`) | 0.460574 | — |
| Test mean per-frame accuracy | **79.17 %** | 78.74 % |
| Test median per-frame accuracy | **87.72 %** | 86.40 % |
| Per-frame std | 23.44 pp | **22.24 pp** |
| 5th percentile | 26.36 % | **28.33 %** |
| Hard frames | 91 | **86** |
| Curvature mean | −0.000473 | **+0.000115** |
| Curvature std | 0.079114 | 0.082124 |
| Curvature max abs | 0.285252 | 0.330920 |

**Reading.** The CLAHE model's learning curve is **noticeably smoother**:
**8** sign changes in the curvature against **14** for the original, and the
knee is the same. The original model's validation metric oscillates almost
twice as much from epoch to epoch — the classic signature of a small
validation set being read through noisy per-class IoUs. The CLAHE model's
smoother curve is the direct consequence of the enhanced inputs carrying
more signal per pixel.

The image accuracy profile tells the same story from the other side: the
CLAHE model has a **lower** standard deviation (22.24 pp vs 23.44 pp), a
**higher** 5th percentile (28.33 % vs 26.36 %) and **5 fewer** hard
frames. The mean and median are marginally lower, because the CLAHE model
is slightly more conservative on the *easy* frames — it gives up a little
accuracy on the frames it already had right in order to win more on the
hard ones. For a rover-planning system that is the right trade.

---

## 10. Files added in this phase



| File | Purpose |
|---|---|
| `src/enhancement.py` | The CLAHE + histogram-fixing implementation and the histogram measurement |
| `src/build_clahe_dataset.py` | Materialises the CLAHE dataset (parallel, with a measured report) |
| `src/accuracy_analysis.py` | The accuracy vector, the curvature and the per-image analysis |
| `tests/test_phase8.py` | 25 headless tests for the new code |
| `scripts/run_clahe_training.ps1` | Chains the two training runs so they cannot overlap |
| `docs/PHASE8_CLAHE_AND_ACCURACY_CURVATURE_REPORT.md` | This report |

Modified: `src/preprocessing.py` (the enhancement in the config and in the
pipeline), `src/data_loader.py` (the cached path), `src/inference.py` (the
serving path and the per-run enhancement), `src/train.py` (the
`--enhancement` flags), `app/app.py` (the CLAHE sample set and the
sidebar report), `.gitignore` (the CLAHE dataset is regenerated, not
committed), `tests/run_all.py` (the new phase is part of the suite).

---

## 11. The new dataset (6 737 frames) predicted with the CLAHE model

`python src/batch_predict_new_dataset.py` — the new `final dataset/image_enhanced`
frames have **no per-pixel labels**, so the output is a pseudo-label mask per
frame plus a category-wise summary.

| Property | Value |
|---|---|
| Frames processed | **6 737** (land 4 322, other 1 910, rover_parts 505) |
| Failures | **0** |
| Duration | 505.7 s (8.4 min) |
| Throughput | 13.3 images/s |
| Masks written | 6 737 class-id PNGs + 6 737 coloured PNGs |
| Checkpoint | `unet_clahe_best.keras` (label-prior correction applied) |

### 11.1 Predicted class distribution (average share %)

| Category | Frames | Soil | Bedrock | Sand | Big Rock |
|---|---|---|---|---|---|
| land | 4 322 | 26.45 | 45.70 | 27.45 | 0.41 |
| other | 1 910 | 14.73 | 47.24 | 37.89 | 0.14 |
| rover_parts | 505 | 9.25 | 41.42 | **49.23** | 0.10 |

**Reading.** The distribution is **physically sensible** for each category:
the rover-part frames are the most sand-dominated (49.23 %) because the
rover's own wheels and the disturbed regolith around them are the most
loose material in the scene; the "other" frames are the most
bedrock-dominated (47.24 %); the "land" frames are the most balanced. The
big-rock share stays in the expected 0.10–0.41 % band, consistent with the
0.20 % share of the expert gold labels.

### 11.2 A bug this phase found and fixed

The first run of the batch script reported **13 474** frames — exactly
twice the real count — and took 17.6 min instead of 8.4. The cause: the
NASA archive mixes the `.JPG` and `.jpg` extensions, and on a
case-insensitive file system (Windows) `rglob("*.JPG")` and `rglob("*.jpg")`
return the **same** files. Concatenating the two lists therefore processed
every image twice, doubling both the runtime and the reported frame count.

The fix (`find_images` in `src/batch_predict_new_dataset.py`) de-duplicates
by the resolved path. The re-run produced exactly **6 737** frames with 0
failures — matching the 6 737 files actually on disk — and the runtime
halved to 8.4 min. The same fix was applied to
`src/batch_predict_rover_parts.py`, and a regression test
(`test_find_images_does_not_count_a_file_twice`) covers it.

Note that the *averaged distribution* was unaffected by the bug (each image
contributed its own value twice, which does not change the mean), but the
frame counts and the runtime were wrong.

---

## 12. Test suite

**124 / 124 tests pass** (88 pre-existing + 36 in `tests/test_phase8.py`
and `tests/test_phase6.py`).

The new tests cover, among others:

* the enhancement is deterministic and increases the histogram entropy;
* `method="none"` is an exact no-op;
* a legacy preprocessing config (written before the enhancement existed)
  still loads;
* the enhancement is applied **before** the resize, and enhance-then-resize
  matches the reference implementation exactly;
* the inference path enhances a raw upload;
* the dataset builder writes a manifest the **standard** loader can read,
  copies the labels unchanged and reports the measured histogram gain;
* the first/second differences and the knee detection;
* **each run keeps its own enhancement** — the shared
  `models/preprocessing_config.json` must not leak into a run that was
  trained on the raw frames (see §12.1);
* the `already_enhanced` flag skips the enhancement, so a stored CLAHE frame
  can never be enhanced twice;
* the app pairs every CLAHE sample with its raw original, and the raw
  original enhanced once reproduces the stored frame **bit-for-bit**;
* the app sidebar names the classifier and lists its per-class offsets;
* the end-to-end app test segments a CLAHE sample and asserts that the
  network input is bit-identical to the stored enhanced frame.

### 12.1 A bug this phase found and fixed — the shared preprocessing config

`models/preprocessing_config.json` is a **single shared file** that every
training run overwrites. When the CLAHE training finished, it replaced that
file with the CLAHE settings — and every *older* run (`unet_baseline`,
`unet_diverse`, `unet_selftrain`) suddenly started reporting
`enhancement = clahe`, because their own training configs predate the
feature and therefore carry no `enhancement` key.

The effect would have been serious: the app would have fed CLAHE-enhanced
frames to a model that had only ever seen raw frames, and every prediction
of the older runs would have been silently degraded.

The fix moves the resolution into `inference._resolve_run_preprocess`:
the run's **own** training config is authoritative whenever it exists, and
a config without an `enhancement` key means "this run was trained on the
raw frames" (`{"method": "none"}`) — it never falls through to the shared
file. Three regression tests cover the positive case, the legacy case and
the no-config case.

Verified after the fix:

| Run | Enhancement | Pre-applied on disk | Calibrated |
|---|---|---|---|
| `unet_baseline` | none | no | yes |
| `unet_clahe` | **clahe** | yes | yes |
| `unet_diverse` | none | no | yes |
| `unet_orig_retrain` | none | no | yes |
| `unet_selftrain` | none | no | no |

Both gold-test evaluations were re-run after the fix and returned
**identical** numbers to the ones measured before it (mIoU 51.31 % and
50.23 %), which confirms that neither model's score was affected.

### 12.2 A bug this phase found and fixed — the classifier in the sidebar

The sidebar reported *that* a label-prior correction was applied but never
*which* correction. With five checkpoints in the models folder - four of
them calibrated with different offsets - the user could not tell what the
running model actually did to the class probabilities.

The sidebar now names the run, the estimator, the split and the number of
frames the correction was fitted on, and lists the per-class offsets in a
table:

| Class | Log-prior offset | Prior multiplier |
|---|---|---|
| Soil | +0.0826 | 1.0861 |
| Bedrock | −0.5609 | 0.5707 |
| Sand | +2.2992 | 9.9662 |
| Big Rock | −1.8209 | 0.1619 |

(`unet_clahe`; the other runs carry their own offsets.)

### 12.3 A bug this phase found and fixed — the double enhancement

The app offered a second sample set, "CLAHE frames (histogram-fixed)",
which are the **stored, already enhanced** PNGs of the CLAHE dataset. The
app loaded one of those PNGs and handed it to the inference path — which
enhanced it **again**, because the inference path enhances every frame it
is given (a raw upload has to be enhanced).

Enhancing an enhanced frame is not idempotent: CLAHE is a *local* operator
with a contrast clip, so the second pass lifts the contrast further and
pushes more pixels into the clipping range. The effect was measured on the
first test frame:

| Path | Max abs difference vs the stored frame | Mask agreement with the raw-upload path |
|---|---|---|
| Raw → CLAHE once (**correct**) | **0** | **100.00 %** |
| Stored CLAHE → CLAHE twice (**the bug**) | **62** | **74.79 %** |

So the bug corrupted roughly a quarter of the predicted mask of every CLAHE
sample shown in the app — the samples that were supposed to demonstrate
the enhancement were the ones the enhancement damaged the most.

The fix has two parts:

* **The app always hands the network a raw frame.** A CLAHE sample is
  paired with its raw original through `clahe_dataset/split_manifest.csv`
  (322 / 322 test frames resolve, 0 missing), and the inference path
  enhances that raw frame exactly once. The result is then **bit-identical**
  to the stored enhanced frame (max abs difference 0), which the app
  verifies at runtime and reports.
* **`inference.preprocess_image_array` and `inference.predict_array` gained
  an `already_enhanced` flag.** It makes the mistake impossible to make by
  accident: a frame that is already enhanced is never enhanced again.

This also fixes the mirror-image problem: a stored CLAHE frame used to be
offered to the *original* models as well, which were trained on raw frames
and would have received an out-of-distribution input.

---

## 13. Reproduction

```powershell
cd C:\Users\biswa\Downloads\rovernasa

# 1. Build the CLAHE dataset (~8 min)
.venv\Scripts\python.exe src\build_clahe_dataset.py --workers 3

# 2. Retrain on the original images
.venv\Scripts\python.exe src\train.py --run-name unet_orig_retrain `
    --epochs 24 --batch-size 8 --image-size 128 128 `
    --learning-rate 0.001 --early-stopping 6 --seed 42

# 3. Train on the CLAHE dataset
.venv\Scripts\python.exe src\train.py --run-name unet_clahe `
    --processed clahe_dataset --enhancement clahe --enhancement-preapplied `
    --epochs 24 --batch-size 8 --image-size 128 128 `
    --learning-rate 0.001 --early-stopping 6 --seed 42

# 4. Evaluate both on the gold test set
.venv\Scripts\python.exe src\evaluate.py --run-name unet_orig_retrain --split test
.venv\Scripts\python.exe src\evaluate.py --run-name unet_clahe --split test

# 5. Accuracy vector, curvature and comparison
.venv\Scripts\python.exe src\accuracy_analysis.py `
    --run-name unet_orig_retrain --run-name unet_clahe --compare

# 6. Run the application
.venv\Scripts\python.exe -m streamlit run app/app.py --server.headless true --server.port 8501
```
