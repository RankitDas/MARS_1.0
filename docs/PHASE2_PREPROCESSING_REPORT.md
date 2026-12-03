# Phase 2 Report — Preprocessing and Input Pipeline

**Project:** Mars Terrain Segmentation Using Deep Learning and U-Net Architecture
**Phase:** 2 of 9
**Status:** Complete — every number below is measured by the scripts in `src/`.

---

## 1. Objective of this phase

Phase 1 established *what* the data is.  Phase 2 turns the raw NASA files into
**training tensors** and proves that the transformation is correct.

The phase answers four questions:

1. How does a raw 1024×1024 NASA frame become a 256×256 (or 128×128) network
   input, and which interpolations are safe?
2. How is the *augmentation* applied so that the image and its label can never
   drift apart?
3. How are the auxiliary masks (rover hardware, terrain beyond 30 m) handled?
4. What loss weights does the measured class imbalance require?

Everything is implemented **once**, in `src/preprocessing.py`, and reused by
the notebook, the trainer, the evaluator and the web application.  A single
implementation is the surest way to avoid the classic bug where the app
renders masks differently from the trainer.

---

## 2. The pipeline

```
raw .JPG (1024²)  +  raw label .png (class ids)
        │
        ├─ load              RGB uint8 image, 2-D class-id mask
        ├─ encode mask       0..3 kept, 255 kept, anything else -> 255
        ├─ aux masks         rover hardware / >30 m region -> IGNORE
        ├─ paired crop       identical window for image and mask
        ├─ rotate / shift    image: reflected border, mask: 255 border
        ├─ flip              horizontal (p=0.5), vertical (p=0.0)
        ├─ photometric       brightness + contrast (image only)
        ├─ resize            image: INTER_AREA, mask: INTER_NEAREST
        └─ normalise         /255 (unit) or (x-mean)/std (standardize)
```

### 2.1 The two absolute rules

| Rule | Why it matters | How it is enforced |
|---|---|---|
| **Masks are never resized with a smoothing interpolation** | `INTER_LINEAR` on a class-id mask invents class 1.5 and destroys the labels | `resize_mask()` uses `INTER_NEAREST` only; unit test asserts that no new class value appears |
| **Geometry is applied identically to image and mask** | A one-pixel drift silently corrupts every label | All transforms come in `paired_*` pairs; any mask pixel without an image pixel becomes `255` (IGNORE) |

Both rules are covered by the automated tests in `tests/test_phase2.py`
(`test_resize_mask_preserves_class_values`,
`test_augmentation_keeps_image_and_mask_aligned`,
`test_rotation_border_becomes_ignore`, …).

### 2.2 Augmentation choices for a rover camera

The defaults are **not** the generic defaults of an image-classification
project, because the data comes from navigation cameras rigidly mounted on a
rover:

| Augmentation | Default | Reason |
|---|---|---|
| Horizontal flip | 0.5 | The camera can look left or right; a mirrored scene is physically plausible |
| Vertical flip | **0.0** | MSL/MER navigation cameras have a fixed horizon; flipping vertically puts the sky at the bottom and teaches an impossible scene |
| Rotation | ±20° | The rover's tilt changes slowly; a 20° band is generous but plausible |
| Translation | ±5 % | Small camera-pointing corrections |
| Random crop | 70–100 % | Zoom-in augmentation; identical window for image and mask |
| Brightness / contrast | 0.8–1.2 | Rover frames are auto-exposed, so illumination varies strongly between sols and terrains |

---

## 3. Auxiliary masks

| Product | Meaning | Treatment |
|---|---|---|
| `MXY` (MSL) / `MRL` (MER) | Rover hardware | Pixels set to `255` — the network must never learn the rover's silhouette |
| `RNG-30M` (MSL) / `RNL-30M` (MER) | Terrain beyond 30 m | Pixels set to `255` — too small to classify and irrelevant for traversability |

NASA already applies both masks to the MSL NavCam labels, so for that subset
the operation is idempotent; for MER (merged but *unmasked*, changelog v0.3)
it actually removes pixels.  The auxiliary masks are resized with
`INTER_NEAREST` (they are binary) and are only used where they exist.

---

## 4. Measured results

Produced by `python src/preprocessing.py` and stored in
`outputs/reports/preprocessing_report.json`.

### 4.1 Split used for the statistics

| Split | Images | Collection groups |
|---|---:|---:|
| Train | 2 446 | 1 604 |
| Validation | 268 | 179 |
| Test (expert gold) | 322 | 284 |

All statistics below are computed **on the training split only** — using the
validation or test split would leak information into the preprocessing.

> **Update after the class-diverse re-acquisition.**  The numbers in this
> section were originally measured on the first, soil-dominated sample
> (268 train / 32 val frames, 93.2 % soil).  After the Phase-4 diagnosis the
> dataset was re-acquired with `--source zenodo-diverse` and re-split with
> `--strategy official-test-stratified` (see the Phase 1 addendum and the
> Phase 3/4 report §4).  The table above is the **current** split; the
> "before" figures are kept in the Phase 3/4 report so the effect of the
> change is documented.

### 4.2 Channel statistics (after resize, before augmentation)

Measured at the **deployed working resolution of 128 × 128 px**:

| Channel | Mean | Std |
|---|---|---|
| R | 0.2260 | 0.1081 |
| G | 0.2260 | 0.1081 |
| B | 0.2260 | 0.1081 |

The three channels are identical because the MSL NavCam frames are
**greyscale** — the "RGB" image is the same data in three channels.  The
project therefore uses `normalization='unit'` (÷255) by default, which keeps
the input in `[0, 1]`, and lets the network's first BatchNorm handle the
rest.  The standardised mode is implemented and tested, but is not the
default.

> The standard deviation depends on the resolution the statistics are taken
> at: **0.1109** at 256 × 256 and **0.1081** at 128 × 128, because a finer
> grid captures more of the high-frequency texture of the Martian surface.
> The numbers above are the ones of the deployed configuration, measured
> with `python src/preprocessing.py --image-size 128 128 --no-figures`.

### 4.3 Class distribution of the training split

| Class | Pixels | Share of annotated pixels | Inverse-frequency weight (p=1) | Soft weight (p=0.5, **used**) |
|---|---:|---:|---:|---:|
| Soil | 549 439 796 | 40.115 % | 0.1283 | 0.4552 |
| Bedrock | 608 902 799 | 44.456 % | 0.1157 | 0.4324 |
| Sand | 190 517 168 | 13.910 % | 0.3699 | 0.7731 |
| Big Rock | 20 810 421 | 1.519 % | 3.3861 | 2.3392 |

* Total annotated pixels: **1 369 670 184** over 2 424 masks with at least one
  labelled pixel (22 of the 2 446 training frames are entirely NULL and are
  dropped by `drop_empty_masks`).
* The **full inverse-frequency** weighting would give soil a weight of 0.128,
  i.e. a 26× penalty for predicting the wrong thing on the dominant class.
  The **softened** weighting (`1 / sqrt(frequency)`, normalised to mean 1) is
  used for the trained model: it still multiplies the rare "big rock" class by
  2.34× while keeping the optimisation well behaved.
* The class balance is the direct consequence of the class-diverse
  acquisition: in the original sample bedrock was only 1.34 % of the
  annotated training pixels, now it is 44.46 % — and the number of training
  frames that contain bedrock rose from 10 to 1 470.

### 4.3.1 Does the class balance survive the downscale?

The class weights above are counted on the **1024 × 1024** masks, but the
network only ever sees the **128 × 128** version.  `src/preprocessing.py`
therefore measures the distribution a second time, on the downscaled masks:

| Class | Share at 1024 × 1024 | Share at 128 × 128 | Difference |
|---|---:|---:|---:|
| Soil | 40.1148 % | 40.1179 % | +0.0031 pp |
| Bedrock | 44.4562 % | 44.4553 % | −0.0009 pp |
| Sand | 13.9097 % | 13.9077 % | −0.0020 pp |
| Big Rock | 1.5194 % | 1.5190 % | −0.0004 pp |

**The largest change of any class share is 0.0032 percentage points**, so
the class weights measured on the source masks are valid at the working
resolution and no re-derivation is needed.

> **The one real cost of the working resolution.**  **27 of the 2 424**
> training frames contain a big rock at 1024 × 1024 but **none at all** at
> 128 × 128: the boulder is smaller than one output cell and simply cannot
> be represented.  Those frames still teach the network about soil, bedrock
> and sand, but they cannot teach it anything about big rock.  This is the
> measured reason why the big-rock IoU stays low, and it is a property of
> the resolution, not of the network.

### 4.4 Configuration written for every later phase

`models/preprocessing_config.json` is the contract between training and the
application:

```json
{
  "image_size": [128, 128],
  "normalization": "unit",
  "apply_auxiliary_masks": true,
  "drop_empty_masks": true,
  "augmentation": {
    "horizontal_flip": 0.5, "vertical_flip": 0.0,
    "rotation_range": 20.0, "translate_range": 0.05,
    "crop_scale_range": [0.7, 1.0],
    "brightness_range": [0.8, 1.2], "contrast_range": [0.8, 1.2],
    "enabled": true
  },
  "seed": 42
}
```

> The Phase-2 exploration run was originally executed at 256×256; the
> **deployed** configuration is 128×128 because the available machine has no
> GPU (see the Phase 4 report).  The file above was therefore re-written
> with `python src/preprocessing.py --image-size 128 128 --no-figures`, and
> the training script rewrites it again with the resolution the checkpoint
> was actually trained at — so the app can never disagree with the model.
>
> The application does not rely on that alone: `src/inference.py` reads the
> **checkpoint's own input shape** and uses it when the two disagree (see
> the Phase 6/7 report §2.2).

---

## 5. Input pipeline

`src/data_loader.py` exposes the same data through two interfaces:

| Interface | Use | Notes |
|---|---|---|
| `AI4MarsSequence` (`tf.keras.utils.Sequence`) | Simple, transparent, easy to explain in a report | Re-seeds the augmentation RNG at the end of every epoch, so each epoch sees a different but reproducible stream |
| `build_tf_dataset` (`tf.data.Dataset`) | Real training runs | `from_generator` around the *same* Python generator, so the preprocessing code is identical; adds shuffling, batching and `prefetch` |

Both read `dataset/processed/split_manifest.csv`, i.e. the leakage-free split
of Phase 1 — the split cannot be bypassed by accident.

### 5.1 The RAM cache

Decoding a 1024×1024 JPEG and resizing it costs far more time than the
network needs for one training step.  `preload_records()` therefore decodes
the whole split **once**, keeps the frames at the working resolution in RAM
and applies the augmentation to those small arrays afterwards.

| Split | Frames | RAM cost at 128×128 |
|---|---:|---:|
| Train | 2 446 | 160 MB |
| Validation | 268 | 17.5 MB |

The augmentation is unchanged — it is simply applied one step later, on the
already-resized arrays — and the pipeline falls back to reading from disk
whenever `--no-cache` is given.

---

## 6. Files created in Phase 2

| File | Purpose |
|---|---|
| `src/preprocessing.py` | The complete, framework-agnostic preprocessing + augmentation pipeline, the class-weight computation and the CLI |
| `src/data_loader.py` | Keras `Sequence` and `tf.data` pipelines over the split manifest |
| `tests/test_phase2.py` | 22 unit tests, including the image/mask alignment proofs || `models/preprocessing_config.json` | The resolved configuration used by training and by the app |
| `outputs/reports/preprocessing_report.json` | All measured statistics of this phase |

---

## 7. How to reproduce

```bash
python src/preprocessing.py --processed dataset/processed --image-size 128 128
python tests/test_phase2.py
```

**Expected output**

```
$ python src/preprocessing.py --processed dataset/processed --image-size 128 128 --no-figures
  train :  2446 images in 1604 groups
  val   :   268 images in 179 groups
  test  :   322 images in 284 groups
[1/4] Measuring channel statistics on the TRAIN split only ...
  images used : 2446
  mean        : ['0.2260', '0.2260', '0.2260']
  std         : ['0.1081', '0.1081', '0.1081']
[2/4] Computing class weights from the TRAIN split ...
  class 0:    549,439,796 pixels  ( 40.115 %)
  class 1:    608,902,799 pixels  ( 44.456 %)
  class 2:    190,517,168 pixels  ( 13.910 %)
  class 3:     20,810,421 pixels  (  1.519 %)
[3/4] Skipping the figures (--no-figures).
[4/4] Saving configuration and report ...
  class balance at 128x128 px : largest change 0.0032 pp
  frames that lose their big rock entirely : 27
```

> `--no-figures` skips the rendering of the three preview figures.  The
> statistics and the configuration are written either way.  The numbers above
> are transcribed from the actual run of 29 November 2026.

---

## 8. Outcome

Phase 2 establishes that:

1. There is **exactly one** definition of "how a NASA file becomes a training
   tensor", shared by the notebook, the trainer, the evaluator and the app.
2. The transformation is **provably safe**: masks are never smoothed and the
   image and its label always move together — both properties are verified by
   automated tests, not by inspection.
3. The 44.6 % NULL area is **excluded from the loss and from every metric**,
   so the reported numbers describe the labelled terrain only.
4. The measured imbalance is turned into an explicit, reproducible **class
   weighting** that is stored in the configuration and used by the trainer.
5. The class weighting is **valid at the working resolution**: the class
   shares change by at most 0.0032 percentage points between 1024 × 1024 and
   128 × 128 (§4.3.1).
6. The cost of the working resolution is **measured, not guessed**: 27 of the
   2 424 training frames lose their big rock entirely when downscaled to
   128 × 128, because a boulder that covers less than one output cell cannot
   be represented (§4.3.1).

Phase 3 can therefore build a network on a tensor definition that is already
verified.

---

*Prepared for academic submission. All numerical results are measured by the
scripts in `src/`; no value in this report is estimated.*
