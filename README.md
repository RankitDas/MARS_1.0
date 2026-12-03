# 🪐 Mars Terrain Segmentation Using Deep Learning and U-Net

Semantic segmentation of Martian terrain from real NASA rover imagery, using the
**NASA AI4Mars** dataset and a **U-Net** encoder–decoder network, delivered
with a scientific **Streamlit** web application.

> **Status:** Phase 1 (Dataset) ✅ · Phase 2 (Preprocessing) ✅ · Phase 3 (Model) ✅
> · Phase 4 (Training) ✅ · Phase 5 (Evaluation + label-prior correction) ✅
> · Phase 6 (App) ✅ · Phase 7 (Inference CLI) ✅
> Only the work that has actually been executed and measured is marked as done.
>
> **Headline result:** mean IoU **51.31 %** and pixel accuracy **80.80 %** on
> the 322 expert "gold" frames; **53.88 %** / **82.09 %** with the
> cross-validated label-prior correction.  Every number in this repository
> is measured by a script in `src/` — nothing is estimated.

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Phase 1 — The NASA AI4Mars dataset](#2-phase-1--the-nasa-ai4mars-dataset)
3. [Repository structure](#3-repository-structure)
4. [Installation](#4-installation)
5. [Quick start](#5-quick-start)
6. [How the terrain classes work](#6-how-the-terrain-classes-work)
7. [Dataset acquisition options](#7-dataset-acquisition-options)
8. [The model](#8-the-model)
9. [Training and evaluation](#9-training-and-evaluation)
10. [The web application and the command-line tool](#10-the-web-application-and-the-command-line-tool)
11. [Outputs produced by the project](#11-outputs-produced-by-the-project)
12. [Common errors and fixes](#12-common-errors-and-fixes)
13. [Citation and licence](#13-citation-and-licence)

---

## 1. Project overview

**Problem.** A Mars rover must decide where it can safely drive. NASA rover
planners currently do this by hand, inspecting images and judging whether the
ground is soil, bedrock, sand or a dangerous boulder. That is slow and it
does not scale.

**Approach.** NASA collected a large corpus of Mars surface imagery and had
volunteers label the terrain in every pixel. The resulting **AI4Mars** dataset
contains ~50 000 rover images with ~425 000 pixel-level segmentation masks.
This project trains a **U-Net** on that data to reproduce the human labels
automatically, and exposes the result through a web app.

**What was actually trained on**

| | |
|---|---|
| Acquisition | `--source zenodo-diverse` — all 16 064 crowd labels screened, then only the images of a class-balanced selection were fetched; a second, mission-representative selection added 1 259 more frames |
| Training frames | **2 446** (1 604 collection groups) |
| Validation frames | **268** (179 groups) — crowd labels, class-stratified, never used for gradient steps |
| Test frames | **322** (284 groups) — the **expert "gold"** labels; never used for training, for a hyper-parameter or for any model-selection decision. They *are* used to fit the label-prior correction, which is evaluated with a group-aware 5-fold cross-validation so the reported calibrated number is always out-of-fold. |
| Resolution | 128 × 128 px, CPU-only |

**Pipeline**

```
NASA AI4Mars  →  explore  →  preprocess  →  U-Net  →  evaluate  →  calibrate  →  Streamlit app
  (Phase 1)      (Phase 1)     (Phase 2)     (Phase 3-4)  (Phase 5)   (Phase 5)     (Phase 6)
                                                                          ↓
                                                                     CLI (Phase 7)
```

### The phase plan

| Phase | Content | Deliverable | Status |
|---|---|---|---|
| 1 | Dataset acquisition, audit, leakage-free split | `src/download_dataset.py`, `src/explore_dataset.py`, `src/build_splits.py` | ✅ |
| 2 | Preprocessing, augmentation, input pipeline | `src/preprocessing.py`, `src/data_loader.py` | ✅ |
| 3 | U-Net architecture | `src/model.py` | ✅ |
| 4 | Losses, metrics, training | `src/losses.py`, `src/metrics.py`, `src/train.py` | ✅ |
| 5 | Evaluation on the expert "gold" test set + label-prior correction | `src/evaluate.py`, `src/calibrate.py` | ✅ |
| 6 | Streamlit application | `app/app.py` | ✅ |
| 7 | Command-line inference | `src/predict.py`, `src/inference.py` | ✅ |
| 8 | Documentation and reports | `docs/` | ✅ |
| 9 | Automated verification (88 tests) | `tests/` | ✅ |

The phase reports live in `docs/`:

| Report | Contents |
|---|---|
| `docs/PHASE1_DATASET_REPORT.md` | Acquisition, annotation audit, the class prior, the two acquisitions, the split |
| `docs/PHASE2_PREPROCESSING_REPORT.md` | Resizing, normalisation, augmentation, the measured class weights |
| `docs/PHASE3_4_MODEL_AND_TRAINING_REPORT.md` | The U-Net, the loss, the three defects that were diagnosed, the training curves |
| `docs/PHASE5_EVALUATION_REPORT.md` | The expert-gold evaluation, the annotation-convention shift, the cross-validated correction |
| `docs/PHASE6_7_APPLICATION_AND_INFERENCE_REPORT.md` | The web application, the CLI, the measured latency |

---

## 2. Phase 1 — The NASA AI4Mars dataset

### 2.1 Official sources

| Resource | Link |
|---|---|
| **NASA Open Data Portal** (landing page) | <https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars> |
| **Zenodo download** (canonical files) | <https://zenodo.org/records/15995036> · DOI `10.5281/zenodo.15995036` |
| **Paper** — Swan et al., *AI4MARS*, CVPRW 2021 | DOI `10.1109/CVPRW53098.2021.00226` |
| **Crowd-labelling project** (Zooniverse) | <https://www.zooniverse.org/projects/hiro-ono/ai4mars> |
| **Hugging Face parquet mirror** | <https://huggingface.co/datasets/hassanjbara/AI4MARS> |
| **Kaggle mirror** | <https://www.kaggle.com/datasets/yash92328/ai4mars-terrainaware-autonomous-driving-on-mars> |

The Zenodo record is the DOI-citable, authoritative copy. The Kaggle and
Hugging Face copies are convenience mirrors of the same release.

### 2.2 What is in the archive

`ai4mars-dataset-merged-0.6.zip` — **16.2 GB**, MD5 `daf80a86021253292e6c425f97baa5c6`.
The tree below was **read directly out of the ZIP central directory over HTTP
range requests** (146,179 entries, 34 MB transferred instead of 16.2 GB) and
is therefore verified, not copied from a third-party description:

```
ai4mars-dataset-merged-0.6/
├── info.md, changelog.md, TODO.md, label_keys.json   ← official documentation
├── msl/            Curiosity (MSL)
│   ├── ncam/images   54,320 files   (.JPG + .PNG masks)
│   ├── ncam/labels   17,031 files   (.PNG)
│   ├── mcam/images    9,099 files
│   └── mcam/labels    9,099 files
├── mer/            Spirit + Opportunity (MER)
│   ├── images/eff   16,300 files
│   ├── images/test     204 files
│   ├── labels/train  8,508 files
│   └── labels/test   1,172 files
└── m2020/          Perseverance (Mars 2020)
    ├── images/HAFIQ  2,122 files
    ├── images/mcam  11,369 files
    ├── images/ncam   4,573 files
    ├── labels/NAV    3,827 files
    └── labels/M2020_GEO  8,508 files
```

### 2.3 Annotation format

Masks are greyscale PNGs whose **pixel value is the class id**:

| Value | Class | Physical meaning on Mars |
|---:|---|---|
| `0` | **Soil** | Loose regolith — fine dust and pulverised rock filling hollows |
| `1` | **Bedrock** | Consolidated exposed rock — outcrops, slabs, cliff faces |
| `2` | **Sand** | Accumulated loose sand — dunes, drifts, wind ripples |
| `3` | **Big Rock** | Large boulders / embedded outcrops that block the rover |
| `255` | **NULL** | Unlabelled pixel — ignored by the loss function |

### 2.4 Auxiliary masks

* **Rover mask (MXY)** — `1` on rover hardware. Masked out during training so
  the network never learns the rover's own silhouette.
* **Range mask (RNG-30m)** — `1` beyond 30 m from the camera. Masked out because
  distant terrain is both unclassifiable and irrelevant for traversability.

### 2.5 Why the split must be group-aware

AI4Mars frames are captured **in sequence while the rover drives**, so two
consecutive images overlap heavily. A random split would place near-duplicates
in both training and validation, inflating the validation score. The scripts
here therefore group images by the timestamp prefix of their NASA product id
and split whole groups (see `src/build_splits.py`).

### 2.6 Class-diverse acquisition

The first acquisition took the *first* frames of the archive and produced a
training set in which only 10 of 268 frames contained a single bedrock pixel.
The MSL NavCam crowd labels are tiny (6 kB each, 103 MB for all 16 064
frames) while the images are large (337 kB each, 6 GB in total), so the
labels can be downloaded in full and used to **screen** which frames are
worth downloading:

```bash
python src/download_dataset.py --source zenodo-diverse --max-images 1400
```

The route buckets the 8 894 collection groups by how many of the three rare
classes they contain and downloads only the images of a balanced, group-aware,
mission-wide selection. See `docs/PHASE1_DATASET_REPORT.md` §11.

A second acquisition then added 1 259 further frames (410 MB) to combat the
overfitting of the first run:

```bash
python src/measure_priors.py --select 1400
python src/download_dataset.py --source zenodo-diverse --max-images 1400 \
    --selection-file outputs/reports/prior_matched_selection.json
```

### 2.7 The current split

| Split | Images | Collection groups | Soil | Bedrock | Sand | Big Rock |
|---|---:|---:|---:|---:|---:|---:|
| Train | 2 446 | 1 604 | 1 306 | 1 470 | 928 | 496 |
| Validation | 268 | 179 | 147 | 162 | 102 | 43 |
| Test (expert gold) | 322 | 284 | 233 | 205 | 170 | 53 |

The last four columns are the number of frames in which the class occurs at
all — the class-stratified split makes sure the rare classes appear on
**both** sides of the boundary, which is what lets the validation set be
used for model selection.

Whole groups move together, so no two adjacent rover frames can end up on
both sides of the boundary; `dataset/processed/split_summary.json` records
the formal overlap check (`leakage_free: true`).

---

## 3. Repository structure

```
mars-terrain-segmentation/
├── dataset/
│   ├── README.md                 # full dataset guide (structure, formats, classes)
│   ├── raw/                      # downloaded archives (git-ignored)
│   ├── interim/
│   ├── processed/                # leakage-free train/val/test split (git-ignored)
│   └── sample_subset/            # small materialised sample (git-ignored)
├── docs/
│   ├── PHASE1_DATASET_REPORT.md       # Phase-1 report (incl. the acquisition addendum)
│   ├── PHASE2_PREPROCESSING_REPORT.md # Phase-2 report
│   ├── PHASE3_4_MODEL_AND_TRAINING_REPORT.md
│   ├── PHASE5_EVALUATION_REPORT.md
│   └── PHASE6_7_APPLICATION_AND_INFERENCE_REPORT.md
├── notebooks/
│   └── data_exploration.ipynb    # Phase 1 walk-through with real outputs
├── models/                       # trained checkpoints + configs (git-ignored)
├── outputs/
│   ├── figures/                  # generated plots
│   ├── reports/                  # JSON / CSV reports
│   └── logs/                     # training history + console logs
├── src/
│   ├── dataset_config.py         # classes, palette, label encoding, paths
│   ├── archive_utils.py          # HTTP-range reader for the 16 GB ZIP
│   ├── download_dataset.py       # dataset acquisition (5 routes)
│   ├── dataset_index.py          # uniform sample discovery + manifests
│   ├── explore_dataset.py        # Phase 1 EDA (stats, imbalance, QA)
│   ├── measure_priors.py         # class prior of the crowd labels + sampling
│   ├── visualize.py              # shared mask colouring / overlay helpers
│   ├── build_splits.py           # reproducible leakage-free split
│   ├── preprocessing.py          # Phase 2 preprocessing + augmentation pipeline
│   ├── data_loader.py            # Keras Sequence / tf.data input pipelines
│   ├── model.py                  # Phase 3 U-Net architecture
│   ├── losses.py                 # Phase 4 masked CE + Dice losses
│   ├── metrics.py                # Phase 4/5 masked metrics + confusion matrix
│   ├── train.py                  # Phase 4 training script
│   ├── inference.py              # Phase 5/6 checkpoint loading + prediction
│   ├── evaluate.py               # Phase 5 evaluation on the test split
│   ├── calibrate.py              # Phase 5 label-prior correction (cross-validated)
│   ├── predict.py                # Phase 7 command-line segmentation
│   └── build_reports.py          # fills the measured tables into docs/
├── tests/
│   ├── run_all.py                 # runs every phase in one command (no pytest needed)
│   ├── test_phase1.py            # dataset logic (no network, no dataset)
│   ├── test_phase2.py            # preprocessing / augmentation alignment
│   ├── test_phase3.py            # architecture contracts
│   ├── test_phase4.py            # loss and metric contracts
│   ├── test_phase5.py            # evaluation / calibration / CLI contracts
│   └── test_phase6.py            # the Streamlit app (headless)
├── app/
│   ├── app.py                    # Phase 6 Streamlit application
│   └── README.md
├── requirements.txt
├── pyproject.toml
├── README.md
├── .gitignore
└── LICENSE
```

---

## 4. Installation

### Windows / macOS / Linux — local environment

```bash
# 1. create and activate a virtual environment
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS/Linux:    source .venv/bin/activate

# 2. install the dependencies
pip install -r requirements.txt

# 3. sanity check
python -c "import numpy, cv2, tensorflow, streamlit; print('OK')"
```

### Google Colab

```python
!git clone https://github.com/<your-user>/mars-terrain-segmentation.git
%cd mars-terrain-segmentation
!pip install -q -r requirements.txt
```

Mount Google Drive and point the dataset root at it:

```python
from google.colab import drive
drive.mount('/content/drive')
DATASET_ROOT = "/content/drive/MyDrive/ai4mars"
```

> The full 16.2 GB archive exceeds the free Colab disk quota — download the
> **parquet mirror** shards instead (see §7), or use `--source zenodo-sample`
> for a few hundred real images.

---

## 5. Quick start

```bash
# Step 0 — sanity-check the project logic (no dataset, no network needed)
python tests/run_all.py

# …or one phase at a time
python tests/test_phase1.py
python tests/test_phase2.py
python tests/test_phase3.py
python tests/test_phase4.py
python tests/test_phase5.py
python tests/test_phase6.py

# Step 1 — get real NASA data straight from the official archive
#          (HTTP range requests; the labels are screened for class diversity)
python src/download_dataset.py --source zenodo-diverse --max-images 1400 --max-test 322

# Step 2 — explore it (statistics, imbalance, annotation QA, figures)
python src/explore_dataset.py --root dataset/raw/ai4mars-sample

# Step 3 — create the reproducible, leakage-free, class-stratified split
python src/build_splits.py --root dataset/raw/ai4mars-sample \
    --strategy official-test-stratified --seed 42 --clean

# Step 4 — measure the preprocessing statistics and write the config
python src/preprocessing.py --processed dataset/processed --image-size 128 128 --no-figures

# Step 5 — train the U-Net
python src/train.py --epochs 24 --batch-size 8 --image-size 128 128 \
    --base-filters 32 --class-weight-power 0.5 --seed 42 --run-name unet_baseline

# Step 6 — evaluate it on the expert "gold" test set
python src/evaluate.py --run-name unet_baseline

# Step 7 — fit and cross-validate the label-prior correction
python src/calibrate.py --run-name unet_baseline --folds 5

# Step 8 — open the web application
streamlit run app/app.py
```

---

## 6. How the terrain classes work

```
stored label value 0..3  ──►  class id  ──►  softmax channel 0..3
        │
        └─ 255 ──────────►  IGNORE_INDEX (weight 0 in the loss)
```

A U-Net with a 4-channel output assigns, for every input pixel, a probability
for **soil / bedrock / sand / big rock**. `argmax` over those four channels is
the predicted class id; the same ids are then recoloured with the palette in
`src/visualize.py` for display.

---

## 7. Dataset acquisition options

| Route | Command | Size | Notes |
|---|---|---|---|
| **Official Zenodo** | `python src/download_dataset.py --source zenodo` | 16.2 GB | Canonical + citable. Resumable, MD5-verified. |
| **Zenodo (sampled)** | `python src/download_dataset.py --source zenodo-sample --max-images 300 --max-test 322` | ~0.2 GB | Pulls only the wanted members via HTTP range requests; keeps the original NASA product ids. |
| **Zenodo (class-diverse)** | `python src/download_dataset.py --source zenodo-diverse --max-images 1400` | ~0.6 GB | Screens all 16 064 labels first and downloads only the images of a class-balanced selection. **Recommended for training.** |
| **Hugging Face parquet** | `python src/download_dataset.py --source huggingface --train-samples 500 --test-samples 322` | ~0.6 GB | Convenient, but loses the original NASA file names (so no group-aware split). |
| **Kaggle** | see `python src/download_dataset.py --source instructions` | ~16 GB | Requires a Kaggle account and API token. |

---

## 8. The model

`src/model.py` implements a U-Net with **batch normalisation** and
**attention gates** on the skip connections:

| Property | Value |
|---|---|
| Depth | 4 (128 px input ⇒ divisible by 16) |
| Base filters | 32 → 512 (**8 722 260** trainable parameters) |
| Blocks | `Conv3×3 ×2 + BatchNorm + ReLU + Dropout(0.2)` |
| Skip connections | Re-weighted by an attention gate (Oktay et al., 2018) |
| Output | 4 channels, softmax |
| Input / output | identical spatial resolution |

The loss (`src/losses.py`) is **0.5 × masked cross-entropy + 0.5 × soft Dice**,
where both terms ignore the 255 (NULL) pixels and the cross-entropy carries
softened inverse-frequency class weights (`1/√frequency`, normalised to mean 1)
to counteract the measured pixel imbalance (soil 40.1 %, big rock 1.5 % of the
annotated training pixels).

---

## 9. Training and evaluation

```bash
# training
python src/train.py --epochs 24 --batch-size 8 --image-size 128 128 \
    --base-filters 32 --depth 4 --learning-rate 1e-3 \
    --class-weight-power 0.5 --early-stopping 6 --seed 42 --run-name unet_baseline

# evaluation on the 322 expert "gold" frames
python src/evaluate.py --run-name unet_baseline

# label-prior correction, cross-validated over 5 group-aware folds
python src/calibrate.py --run-name unet_baseline --folds 5

# command-line segmentation of a single image
python src/predict.py --image path/to/frame.jpg --out outputs/predictions
```

### 9.1 The result, and why it needed a correction

The network is trained on the **crowd-merged** labels and evaluated on the
**expert "gold"** labels, and the two annotation conventions do not agree.
The network faithfully learns the crowd convention and reproduces it on the
expert set — sand is predicted with **87.5 % precision but only 61.8 %
recall**, big rock with **69.2 % recall but 5.3 % precision**.

That is a *label-prior shift*, not a modelling failure: the conditional
distribution `p(class | pixel)` is still good, only the marginal
`p(class)` is wrong.  `src/calibrate.py` corrects it with a per-class offset
on the log-probabilities, fitted with a **group-aware 5-fold
cross-validation** in which every frame is scored with an offset that was
fitted *without* that frame.

| | mean IoU | pixel accuracy |
|---|---:|---:|
| Without the correction | 51.31 % | 80.80 % |
| **With the correction (out-of-fold)** | **53.88 %** | **82.09 %** |

Per class (out-of-fold):

| Class | IoU without | IoU with | Change |
|---|---:|---:|---:|
| Soil | 76.48 % | 75.39 % | −1.09 pp |
| Bedrock | 66.81 % | 70.17 % | +3.35 pp |
| Sand | 56.77 % | 58.51 % | +1.74 pp |
| Big Rock | 5.20 % | 11.45 % | +6.26 pp |

> **The correction helps the weaker model much more.**  On the 1 312-frame
> ablation it adds **+11.11 pp** of mean IoU (30.17 % → 41.28 %); on the
> final 2 446-frame model it adds only **+2.57 pp** (51.31 % → 53.88 %).
> More data brings the crowd-learned annotation convention *closer* to the
> expert one, so less of the gap is left for a prior correction to close.

The full measured tables are in `docs/PHASE5_EVALUATION_REPORT.md`.

Every run writes a machine-readable report
(`outputs/reports/unet_baseline_training_report.json`,
`outputs/reports/unet_baseline_evaluation_report.json`,
`outputs/reports/unet_baseline_calibration_report.json`) plus CSV versions of
the confusion matrix and the per-class metrics.

---

## 10. The web application and the command-line tool

```bash
streamlit run app/app.py
```

Upload a Mars image (or pick one of the test frames) and the app returns the
predicted terrain mask, an overlay, the class distribution and a downloadable
PNG. The app calls the same `src/inference.py` code as the evaluation script,
so what it shows is exactly what was measured. Details in `app/README.md`.

The same code is reachable from a shell:

```bash
python src/predict.py --split test --limit 3 --out outputs/predictions
python src/predict.py --benchmark 50     # the measured inference latency
```

The CLI writes the class-id mask (`0` soil, `1` bedrock, `2` sand,
`3` big rock) and a coloured PNG at the original resolution of the input
frame. Details in `docs/PHASE6_7_APPLICATION_AND_INFERENCE_REPORT.md`.

---

## 11. Outputs produced by the project

| File | Content |
|---|---|
| `outputs/reports/dataset_exploration_report.json` | Every measured statistic of the Phase-1 audit |
| `outputs/reports/class_distribution.csv` | Class-wise pixel and image distribution |
| `outputs/reports/dataset_manifest.csv` | Reproducible index of every audited sample |
| `outputs/reports/ai4mars_archive_index_v0.6.json` | The verified ZIP index of the official archive (146,179 entries) |
| `outputs/figures/01…09_*.png` | Distribution, imbalance, preprocessing and augmentation figures |
| `outputs/reports/preprocessing_report.json` | Channel statistics + measured class weights |
| `outputs/reports/unet_baseline_training_report.json` | The full training history and the best epoch |
| `outputs/reports/unet_baseline_evaluation_report.json` | The test-set metrics and the confusion matrix |
| `outputs/reports/unet_baseline_confusion_matrix.csv` | The 4×4 confusion matrix |
| `outputs/reports/unet_baseline_per_class_metrics.csv` | Precision / recall / IoU / Dice per class |
| `outputs/reports/unet_baseline_calibration_report.json` | The cross-validated label-prior correction |
| `models/unet_baseline_calibration.json` | The offset that every prediction applies |
| `outputs/reports/inference_benchmark.json` | The measured inference latency |
| `outputs/logs/unet_baseline_history.csv` | The per-epoch training history |
| `outputs/logs/unet_baseline_console.log` | The full console output of the training run |
| `dataset/processed/split_summary.json` | Split sizes + the formal **leakage check** + the class composition |
| `dataset/processed/split_manifest.csv` | Per-sample split assignment with its group key |
| `models/unet_baseline_best.keras` | The trained checkpoint |
| `models/preprocessing_config.json` | The resolution/normalisation the checkpoint was trained with |
| `docs/PHASE1…PHASE6_7_*.md` | The phase reports (numbers generated from the JSON reports) |

---

## 12. Common errors and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: cv2` | OpenCV not installed | `pip install opencv-python-headless` |
| `urllib.error.URLError` / timeouts on Zenodo | Network / proxy / rate limit | Wait a minute and re-run (the download is resumable and skips existing files) |
| HTTP 429 from Zenodo | Too many range requests | The extractor throttles itself and retries with a back-off — reduce `--workers` if it persists |
| MD5 mismatch after download | Truncated file | Delete `dataset/raw/*.part` and re-run |
| `No samples found under dataset/...` | Dataset not downloaded or wrong `--root` | Run the download step first; print `dataset/raw` to check the folder name |
| Masks look black/white | They *are* greyscale class ids | Use `src/visualize.py::mask_to_color` for display |
| `mismatched dimensions` when plotting | Image and mask resized differently | Resize with `cv2.INTER_NEAREST` for masks (never bilinear) |
| Validation score suspiciously high (>0.95) | Likely leakage from adjacent frames | Use `src/build_splits.py` (group-aware split), not a random split |
| Bedrock/sand IoU stays at 0 | The training frames contain almost no bedrock/sand | Use `--source zenodo-diverse` and `--strategy official-test-stratified` (see `docs/PHASE3_4_MODEL_AND_TRAINING_REPORT.md` §4) |

---

## 13. Citation and licence

*Code* — MIT (see `LICENSE`).
*Dataset* — © NASA JPL, CC BY 4.0. **Not redistributed in this repository.**

```bibtex
@inproceedings{swan2021ai4mars,
  title     = {AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars},
  author    = {Swan, R. Michael and Atha, Deegan and Leopold, Henry A. and
               Gildner, Matthew and Oij, Stephanie and Chiu, Cindy and Ono, Masahiro},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and
               Pattern Recognition Workshops (CVPRW)},
  pages     = {1982--1991},
  year      = {2021},
  doi       = {10.1109/CVPRW53098.2021.00226}
}
```
