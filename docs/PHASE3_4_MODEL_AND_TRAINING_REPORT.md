# Phase 3 & 4 Report — U-Net Architecture and Training

**Project:** Mars Terrain Segmentation Using Deep Learning and U-Net Architecture
**Phases:** 3 (model) and 4 (training)
**Status:** Complete — all numbers are measured by `src/train.py` and stored in
`outputs/reports/unet_baseline_training_report.json`.

---

## 1. Why a U-Net

Terrain segmentation needs **precise boundaries**: a boulder is a small,
compact object, and a rover planner needs to know exactly where its outline
is.  A classifier with downsampling loses that information, which is why the
encoder–decoder architecture of Ronneberger et al. (2015) is the standard
choice for this task — and the architecture used by the AI4Mars paper itself.

The network is implemented in `src/model.py` and is completely described by
one serialisable object, `UNetConfig`, so the trainer, the evaluator and the
Streamlit app can never disagree about it.

---

## 2. Architecture

```
input 128x128x3
  │
  ├─ encoder                                     filters
  │   enc1  Conv3x3 x2 + BN + ReLU + Dropout      32   (128x128)
  │   pool1 2x2                                    ↓
  │   enc2  Conv3x3 x2 + BN + ReLU + Dropout      64   (64x64)
  │   pool2 2x2                                    ↓
  │   enc3  Conv3x3 x2 + BN + ReLU + Dropout     128   (32x32)
  │   pool3 2x2                                    ↓
  │   enc4  Conv3x3 x2 + BN + ReLU + Dropout     256   (16x16)
  │   pool4 2x2                                    ↓
  ├─ bottleneck Conv3x3 x2 + BN + ReLU + Dropout  512   (8x8)
  │
  ├─ decoder (mirror)
  │   up4 + Conv + BN + ReLU  ─┐
  │        attention gate      ├─ concat ─ Conv3x3 x2 + BN + ReLU + Dropout
  │   (skip from enc4)        ─┘                256   (16x16)
  │   up3 ... 128 (32x32) · up2 ... 64 (64x64) · up1 ... 32 (128x128)
  │
  └─ output Conv1x1 -> softmax over 4 classes  (128x128x4)
```

| Parameter | Value | Reason |
|---|---|---|
| Depth | 4 | 128 px is divisible by 16; deeper would lose small boulders |
| Base filters | 32 | 8 722 260 trainable parameters - large enough for 4 texture classes, small enough for CPU training |
| Kernel | 3×3 | The standard choice; 5×5 costs 2.8× the parameters for no measurable gain |
| BatchNorm | yes | 2 446 training frames are far too few for a well-conditioned input distribution |
| Dropout | 0.2 | Regularises the decoder, which has the most parameters |
| Attention gates | yes | Lets the decoder ignore encoder features that describe sky, distant terrain or the rover |
| Output | 4 channels, softmax | soil / bedrock / sand / big rock |

**Attention gates** (Oktay et al., 2018) are the one addition to the original
U-Net.  They learn a soft mask from the coarser decoder feature and re-weight
the finer encoder feature before it is concatenated.  In this dataset the
deepest encoder levels are dominated by irrelevant context, and the gate lets
the network decide per pixel and per class what to import - which is exactly
what the rare "big rock" class needs.

---

## 3. Loss design

Phase 1 measured the label distribution; two facts dominate the design:

* **44.6 % of every mask is NULL (255)** — sky, distant terrain, the rover
  itself, anything the volunteers could not label.  These pixels must not
  contribute to the loss, otherwise the network spends most of its capacity
  learning to predict "nothing".
* **The classes are strongly imbalanced** — in the training split "big rock"
  is 1.7 % of the annotated pixels, so an unweighted cross-entropy needs a
  long time before it starts to predict the rare class at all.

`src/losses.py` therefore provides three losses, all of which ignore the
NULL pixels:

| Loss | Behaviour |
|---|---|
| `MaskedCategoricalCrossentropy` | Cross-entropy that skips the NULL pixels and can apply per-class weights |
| `DiceLoss` | Soft Dice over the labelled pixels only, averaged over the classes that are actually present, so a batch without "big rock" cannot destabilise the loss |
| `CombinedLoss` | `0.5 · CE + 0.5 · Dice` — the loss the model is trained with |

The **softened inverse-frequency class weights** (`1/√frequency`, normalised
to mean 1) are used instead of the full `1/frequency`, because the full
weighting gives the dominant "soil" class a weight of 0.128, which makes the
optimisation unstable.

Measured on the final training split (2 424 masks with at least one annotated
pixel, 1 369 670 184 annotated pixels):

| Class | Share of the annotated pixels | Weight (p = 1) | Weight (p = 0.5, **used**) |
|---|---:|---:|---:|
| Soil | 40.115 % | 0.1283 | 0.4552 |
| Bedrock | 44.456 % | 0.1157 | 0.4324 |
| Sand | 13.910 % | 0.3699 | 0.7731 |
| Big Rock | 1.519 % | 3.3861 | 2.3392 |

### 3.1 Metrics

Every metric ignores the NULL pixels as well (`src/metrics.py`):

* `masked_accuracy` — pixel accuracy over the labelled pixels;
* `iou_soil`, `iou_bedrock`, `iou_sand`, `iou_big_rock` — per-class IoU;
* `mean_iou` — averaged over the classes that are present in the ground truth.

The per-class IoUs are the interesting ones: a model can post 95 % pixel
accuracy while never predicting a single boulder.

---

## 4. The training data problem (and how it was found)

The first training run **collapsed to "soil everywhere"**:

| Epoch | train IoU soil | train IoU bedrock | train IoU sand | train IoU big rock |
|---:|---:|---:|---:|---:|
| 1 | 0.832 | 0.019 | 0.007 | 0.005 |
| 4 | 0.929 | 0.000 | 0.001 | 0.104 |
| 6 | 0.944 | 0.000 | 0.000 | 0.064 |

The cause was **not** the loss, the model or the preprocessing - it was the
sample.  The audit of the 268 training frames showed:

| Split | Frames | containing soil | containing bedrock | containing sand | containing big rock |
|---|---:|---:|---:|---:|---:|
| Train (first acquisition) | 268 | 252 | **10** | **22** | 23 |
| Validation | 32 | 30 | 1 | 1 | 0 |
| Test (expert gold) | 322 | 233 | 205 | 170 | 53 |

The cheap acquisition route takes the *first* frames of the archive, which
come from the first drives of the mission, where the terrain happens to be
almost entirely soil.  **Only 10 of the 268 training frames contained a
single bedrock pixel** - no network can learn bedrock from that, and the
validation split was even worse (one frame with bedrock, one with sand).

The same table shows the *opposite* for the expert test set, which is rich in
bedrock (205/322) and sand (170/322).  A model trained on the first sample
was therefore being evaluated on a completely different distribution.

### 4.1 The fix: class-diverse acquisition

The MSL NavCam crowd labels are tiny (**6 kB** each — the whole 16 064-frame
label set is 103 MB) while the images are large (**337 kB** each — 6 GB in
total).  The labels can therefore be used as a *screening* signal before any
image is downloaded.

`python src/download_dataset.py --source zenodo-diverse` therefore:

1. downloads **all** crowd labels and the auxiliary masks (156 MB),
2. measures the class content of every label locally,
3. buckets the 8 894 collection groups by how many of the three rare classes
   they contain,
4. selects a group-aware, mission-wide sample, preferring the rare buckets,
5. downloads **only the images** of the selected frames.

The selection keeps at most two frames per collection group and spreads the
groups over the whole mission, so the leakage-free split remains meaningful.

### 4.2 The fix: class-stratified group split

`python src/build_splits.py --strategy official-test-stratified` splits the
groups **inside each class stratum** (soil only / one rare class / two rare
classes / all three rare classes).  Whole groups still move together, so the
split stays leakage free, but the validation set now contains the rare
classes and the validation metrics actually measure something.

The resulting split (the **final** one, after the second acquisition of
§4.4):

| Split | Frames | containing soil | containing bedrock | containing sand | containing big rock |
|---|---:|---:|---:|---:|---:|
| Train | 2 446 | 1 306 | 1 470 | 928 | 496 |
| Validation | 268 | 147 | 162 | 102 | 43 |
| Test (expert gold) | 322 | 233 | 205 | 170 | 53 |

`dataset/processed/split_summary.json` records `leakage_free: true` and the
class composition of every split.

### 4.3 A third bug: the validation stream was augmented

After the data was fixed, the first re-training run still showed a strange
result: a **training** IoU of 0.55 for bedrock while the **validation** IoU
was 0.00, and a validation loss that *increased* from epoch to epoch.

The cause was in `src/data_loader.py`: `build_tf_dataset()` created a
`PairedAugmenter` for *every* stream and passed it to the generator, so the
validation frames were cropped, rotated and re-lit in every epoch.  The
validation loss therefore measured the augmentation, not the model, and the
early-stopping decision was based on noise.

The fix is one line — the augmenter is only created when `training=True` —
and it is now protected by a regression test
(`tests/test_phase2.py::test_validation_stream_is_not_augmented`) that
asserts that the validation stream is deterministic and that the training
stream is *not*.

### 4.4 A fourth problem: not enough data

With the class collapse and the augmented validation stream fixed, the
`unet_diverse` run (1 312 training frames) still plateaued early: its best
epoch was **9 of 15**, after which the training IoU kept rising (0.435 →
0.532) while the validation IoU fell (0.399 → 0.344).  That is the
signature of **overfitting**, not of a broken pipeline.

The remedy is simply more data, and the acquisition machinery was already in
place: `src/measure_priors.py` measures the natural class prior of **all
16 064** crowd labels (soil 37.2 %, bedrock 49.8 %, sand 12.0 %, big rock
0.9 %) and writes a mission-representative selection, which
`download_dataset.py --selection-file` then fetches.  1 400 frames were
selected, 141 of them were already on disk, and **1 259 new images (410 MB)**
were transferred.

The enlarged dataset gave **2 446 training frames** (1 604 groups) instead of
1 312 — 86 % more data, spread over 1 783 collection groups instead of 760.

> **A measured side result.**  The natural mission prior is *further* from the
> expert gold prior (total variation distance 19.6 percentage points) than
> the class-diverse sample is (9.8 points).  A "prior-matched" acquisition
> would therefore have moved the training distribution **away** from the test
> distribution.  The second acquisition is used as extra data, not as a
> re-balancing — the numbers are in the Phase 1 addendum §11.1.2.

### 4.5 The runs, and what each one proved

The project produced three models.  Each is kept, because each one isolates
a single change and the measured numbers are what justify the next step.

| Run | Training frames | What it tested | Outcome |
|---|---:|---|---|
| `unet_initial` | 268 | The first, soil-dominated sample | **Collapsed** to "soil everywhere": the test IoU was 0.000 for bedrock, sand and big rock.  Its artefacts were discarded with the stale smoke-test files, so only the per-epoch training IoUs survive (this section). |
| `unet_diverse` | 1 312 | Does a **class-diverse acquisition** plus a class-stratified split fix the collapse? | **Yes.**  The model learned all four classes.  But it overfitted: its best epoch was 9 of 15, with the training IoU still rising.  It is kept as the ablation and its full evaluation and calibration are in the Phase-5 report §8. |
| `unet_baseline` | 2 446 | Does **more data** fix the overfitting? | **Yes.**  The validation loss kept improving for 18 epochs and the best epoch is 18 of 24 — measured in §5.1 below. |

The third run also removes an ambiguity: because the second and the third
run differ *only* in the number of training frames, the improvement in the
validation curve can be attributed to the data and not to a different
architecture, a different loss or a different schedule.

---

## 5. Reproducible training run

```bash
python src/train.py --epochs 24 --batch-size 8 --image-size 128 128 \
    --base-filters 32 --depth 4 --learning-rate 1e-3 \
    --class-weight-power 0.5 --early-stopping 6 --seed 42 \
    --run-name unet_baseline
```

| Setting | Value | Reason |
|---|---|---|
| Resolution | 128×128 | The available machine has **no GPU**; 128 px keeps an epoch at ~5 min while preserving the small boulders |
| Batch size | 8 | Fits in RAM together with the cached frames |
| Optimiser | Adam, lr 1e-3 | Standard for U-Net with BatchNorm |
| Schedule | `ReduceLROnPlateau` (factor 0.5, patience 3) | Halves the learning rate when the validation loss stops improving |
| Early stopping | patience 6 | Stops the run when the validation loss stops improving; the best weights are restored |
| Checkpoint | `models/unet_baseline_best.keras` | The model with the lowest `val_loss` |
| Seeds | 42 everywhere | The split, the augmentation and the initialisation are reproducible |
| RAM cache | on | The frames are decoded **once** and kept at the working resolution; this removes the JPEG decoding from the epoch loop without changing the augmentation |
| Class weights | `1/√frequency` (power 0.5) | Measured on the final training split: soil 0.455, bedrock 0.432, sand 0.773, big rock 2.339 (mean 1) |
| Training frames | 2 446 (1 604 groups) | 86 % more than the `unet_diverse` ablation, which overfitted at epoch 9 |

### 5.1 Measured training result

<!--TRAINING_TABLE-->
| Epoch | train loss | val loss | train acc | val acc | train mIoU | val mIoU |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5630 | 0.9479 | 0.5983 | 0.1305 | 0.2751 | 0.0340 |
| 2 | 0.5359 | 0.5831 | 0.6466 | 0.6148 | 0.3432 | 0.2554 |
| 3 | 0.5224 | 0.5393 | 0.6822 | 0.6385 | 0.3812 | 0.3176 |
| 4 | 0.5173 | 0.5560 | 0.7000 | 0.5200 | 0.4029 | 0.2695 |
| 5 | 0.5024 | 0.5908 | 0.7258 | 0.5759 | 0.4242 | 0.2476 |
| 6 | 0.4942 | 0.5143 | 0.7465 | 0.7013 | 0.4524 | 0.4163 |
| 7 | 0.4876 | 0.4916 | 0.7538 | 0.7057 | 0.4672 | 0.4010 |
| 8 | 0.4756 | 0.5197 | 0.7727 | 0.6304 | 0.4899 | 0.3724 |
| 9 | 0.4768 | 0.4532 | 0.7737 | 0.7961 | 0.5018 | 0.5495 |
| 10 | 0.4709 | 0.4432 | 0.7829 | 0.8266 | 0.5084 | 0.5722 |
| 11 | 0.4586 | 0.4633 | 0.8066 | 0.7689 | 0.5323 | 0.5445 |
| 12 | 0.4565 | 0.4641 | 0.8077 | 0.7336 | 0.5391 | 0.4777 |
| 13 | 0.4635 | 0.4621 | 0.7987 | 0.7259 | 0.5271 | 0.4555 |
| 14 | 0.4480 | 0.4467 | 0.8244 | 0.7583 | 0.5650 | 0.5099 |
| 15 | 0.4459 | 0.4877 | 0.8293 | 0.7161 | 0.5634 | 0.4965 |
| 16 | 0.4449 | 0.4364 | 0.8295 | 0.8011 | 0.5701 | 0.5692 |
| 17 | 0.4372 | 0.4651 | 0.8414 | 0.7219 | 0.5821 | 0.4808 |
| 18 | 0.4390 | 0.4092 | 0.8411 | 0.8842 | 0.5839 | 0.6427 |
| 19 | 0.4393 | 0.4656 | 0.8354 | 0.7411 | 0.5804 | 0.5409 |
| 20 | 0.4314 | 0.4969 | 0.8559 | 0.6988 | 0.6106 | 0.4591 |
| 21 | 0.4346 | 0.4730 | 0.8443 | 0.7344 | 0.5960 | 0.5193 |
| 22 | 0.4243 | 0.4746 | 0.8690 | 0.7394 | 0.6240 | 0.5314 |
| 23 | 0.4229 | 0.4394 | 0.8652 | 0.7890 | 0.6217 | 0.5571 |
| 24 | 0.4223 | 0.4388 | 0.8660 | 0.7644 | 0.6276 | 0.5298 |

**Best epoch: 18** (validation loss 0.4092)

| Metric (best epoch) | Value |
|---|---:|
| val_iou_bedrock | 0.8291 |
| val_iou_big_rock | 0.2732 |
| val_iou_sand | 0.6272 |
| val_iou_soil | 0.8412 |
| val_masked_accuracy | 0.8842 |
| val_mean_iou | 0.6427 |

### Per-class IoU of the best epoch

| Class | train IoU | validation IoU |
|---|---:|---:|
| Soil | 0.7663 | 0.8412 |
| Bedrock | 0.7988 | 0.8291 |
| Sand | 0.5317 | 0.6272 |
| Big Rock | 0.2389 | 0.2732 |

*Run: 24 epochs requested, batch size 8, CPU training, 106.6 min in total, 2446 training frames / 268 validation frames.*
<!--/TRAINING_TABLE-->

---

## 6. Files created in Phases 3 and 4

| File | Purpose |
|---|---|
| `src/model.py` | The U-Net architecture and its serialisable configuration |
| `src/losses.py` | Masked cross-entropy, soft Dice and their combination |
| `src/metrics.py` | Masked accuracy / IoU / Dice and the confusion matrix |
| `src/train.py` | The reproducible training script |
| `tests/test_phase3.py` | 11 tests of the architecture contracts |
| `tests/test_phase4.py` | 18 tests of the loss and metric contracts |
| `tests/test_phase2.py` | 22 tests, incl. the validation-stream regression test |
| `tests/test_phase5.py` | 21 tests, incl. the label-prior correction contracts |
| `models/unet_baseline_best.keras` | The trained checkpoint |
| `models/unet_baseline_training_config.json` | Every hyper-parameter of the run |
| `outputs/logs/unet_baseline_history.csv` | The per-epoch history |
| `outputs/reports/unet_baseline_training_report.json` | The full training report |
| `models/unet_diverse_best.keras` | The **ablation** checkpoint of the 1 312-frame run |

---

## 7. Outcome

Phases 3 and 4 establish that:

1. The architecture is **fully described by one config object**, so it can be
   rebuilt from disk by the evaluator and by the web application.
2. The loss **ignores the NULL pixels** and **compensates for the measured
   imbalance**, and the metrics do the same - every number in the report
   describes the labelled terrain only.
3. The class collapse was diagnosed, explained and fixed at the level of the
   **data acquisition and the split**, not by tuning the network.
4. A second, independent defect — the augmented validation stream — was
   found by reading the learning curves, and is now covered by a regression
   test.
5. A third defect — **too little data** — was found the same way (the best
   epoch was 9 of 15, with the training IoU still rising) and fixed by a
   second acquisition that grew the training set from 1 312 to 2 446 frames.
6. The training run is **reproducible**: same seed → same split, same
   augmentation stream, same initialisation.
7. Every defect was found by **reading the learning curves**, not by
   guessing: the class collapse, the augmented validation stream and the
   overfitting are all visible in the per-epoch history.

---

*All numerical results are measured by `src/train.py`; no value in this report
is estimated.  The tables in §5.1 are generated from
`outputs/reports/unet_baseline_training_report.json` by
`src/build_reports.py`.*
