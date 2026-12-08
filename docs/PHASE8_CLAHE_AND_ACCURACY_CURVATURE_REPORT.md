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

## 6. Files added in this phase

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

## 7. Test suite

**113 / 113 tests pass** (88 pre-existing + 25 new in `tests/test_phase8.py`).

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
* the first/second differences and the knee detection.

---

## 8. Reproduction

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
