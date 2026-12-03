# Phase 1 Report — NASA AI4Mars Dataset Acquisition, Understanding and Audit

**Project:** Mars Terrain Segmentation Using Deep Learning and U-Net Architecture
**Phase:** 1 of 9
**Status:** Complete — all statistics below are **measured** from the downloaded NASA files.

---

## 1. Objective of this phase

Before any model can be trained, three questions must be answered with
evidence:

1. **What exactly is the data, and where does it officially come from?**
2. **What do the labels actually mean, and how are they encoded?**
3. **Is the data fit for training — balanced, complete and free of leakage?**

This report answers all three and produces the reproducible dataset
organisation that every later phase builds on.

---

## 2. Official source and provenance

| Item | Value |
|---|---|
| Dataset | **AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars** |
| Publisher | NASA Jet Propulsion Laboratory (JPL) / Caltech |
| NASA landing page | <https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars> |
| File repository | Zenodo record **15995036**, DOI `10.5281/zenodo.15995036` |
| Primary paper | R. M. Swan, D. Atha, H. A. Leopold, M. Gildner, S. Oij, C. Chiu, M. Ono, *AI4MARS*, CVPR Workshops (AI4Space) 2021, pp. 1982–1991, DOI `10.1109/CVPRW53098.2021.00226` |
| Aerospace companion paper | DOI `10.1109/AERO53065.2022.9843615` |
| Label source | Zooniverse project `hiro-ono/ai4mars` |
| Licence | CC BY 4.0 (Zenodo record) |

**Published archives**

| File | Size | MD5 | Purpose |
|---|---|---|---|
| `ai4mars-dataset-merged-0.6.zip` | 16,232,481,989 B (16.2 GB) | `daf80a86021253292e6c425f97baa5c6` | Full merged dataset |
| `ai4mars-labels-unmerged.zip` | 1,565,964,853 B (1.6 GB) | `49fc7a969dfddc0c06d0020edda432c2` | Raw per-labeler masks (uncleaned) |

**Scale** (per the NASA paper and the archive's own `info.md`): ~50 K images and
~425 K merged segmentation masks from Perseverance, Curiosity, Opportunity and
Spirit; each image labelled by ~5–10 volunteers; ~1.5 K expert-annotated
"gold" labels from NASA rover planners and scientists.

**NASA's own data-quality ranking** (`changelog.md`, v0.5):
`MSL NavCam > MER > MSL MastCam > M2020 NAV > M2020 Geology`.

---

## 3. How the archive was actually inspected

The official archive is a single 16.2 GB ZIP. Rather than trusting a
third-party description of its contents, the tree below was obtained by
reading the **ZIP central directory** directly.

A ZIP stores its table of contents at the *end* of the file. Zenodo's content
endpoint supports HTTP `Range` requests, so `src/archive_utils.py` implements
a seekable, read-only file object over HTTP (`HttpRangeFile`) and hands it to
Python's `zipfile.ZipFile`. Only the requested byte ranges are transferred.

| Measurement | Value |
|---|---|
| Entries inspected | **146,179** |
| Data transferred to read the index | **34 MB** (5 range requests) |
| Data that a naive download would have cost | 16.2 GB |

This same mechanism extracts *only* the wanted members, which is what makes
`--source zenodo-sample` possible on a laptop connection. The full index was
saved to `outputs/reports/ai4mars_archive_index_v0.6.json` for auditability.

### Verified tree

```
ai4mars-dataset-merged-0.6/
├── info.md                     official documentation: taxonomy + label policies
├── changelog.md                version history, data-quality ranking
├── TODO.md
├── label_keys.json             machine-readable NAV + M2020_GEO keys
│
├── msl/                        Curiosity (MSL)
│   ├── ncam/images/edr           18,127  .JPG   raw EDR images
│   ├── ncam/images/mxy           18,097  .png   rover masks
│   ├── ncam/images/rng-30m       18,096  .png   30 m range masks
│   ├── ncam/labels/train         16,064  .png   merged crowd-sourced labels
│   ├── ncam/labels/test/masked-gold-min1-100agree   322
│   ├── ncam/labels/test/masked-gold-min2-100agree   322
│   ├── ncam/labels/test/masked-gold-min3-100agree   322
│   ├── mcam/images                9,099  .JPG   colour MastCam
│   └── mcam/labels/train          9,099  .png
│
├── mer/                        Spirit + Opportunity (MER)
│   ├── images/eff               16,300  .JPG
│   ├── images/test                 204  .JPG
│   ├── labels/train/merged-unmasked  8,507  .png
│   ├── labels/test/masked-gold-min1-100agree  204
│   ├── labels/test/masked-gold-min2-100agree  204
│   ├── labels/test/masked-gold-min3-100agree  205
│   └── labels/test/raw_unmerged         559  (uncleaned, for noise studies)
│
└── m2020/                      Perseverance (Mars 2020)
    ├── images/HAFIQ              2,122  .jpeg
    ├── images/mcam              11,369  .jpg
    ├── images/ncam               4,573  .jpeg/.jpg
    ├── labels/NAV                3,827  .png   4-class traversability labels
    └── labels/M2020_GEO/mcam     6,355  .png   22-class geology labels (beta)
    └── labels/M2020_GEO/ncam     2,153  .png
```

> The NASA documentation files were extracted from the archive itself and are
> reproduced in `dataset/raw/nasa_docs/`.

---

## 4. The terrain taxonomy

### 4.1 NAV taxonomy (the one this project solves)

Transcribed from the archive's own `label_keys.json`:

| Value | Official key | Class | Physical meaning | Traversability implication |
|---:|---|---|---|---|
| `0` | `soil` | **Soil** | Loose regolith: fine dust, sand and pulverised rock particles; fills hollows and accumulates around obstacles | Usually safe, but deep loose soil on a slope causes wheel slip and sinkage |
| `1` | `bedrock` | **Bedrock** | Consolidated exposed rock — outcrops, flat slabs, cliff faces | Generally safest when flat; vertical faces and ledges are obstacles |
| `2` | `sand` | **Sand** | Accumulated loose sand — dunes, drifts, wind ripples; common in crater floors | Slip and sinkage risk; deep ripples are hard to climb |
| `3` | `big rock` | **Big Rock** | Large boulders / embedded outcrops big enough to obstruct the rover (roughly > 0.5 m). NASA notes there are few images of big rock *alone* | Hazard: can damage wheels, block the path or trap the rover |
| `255` | `null` | **NULL** | No annotation for this pixel | Ignored by the loss function (weight 0) |

Because the value range is only `0…3`, a label PNG looks almost black and
white in any viewer. The project therefore always renders masks through
`src/visualize.py` with a fixed palette:

```
#D9A441  soil      #8C6D46  bedrock
#E7C87A  sand      #C1443A  big rock
#2B2B2B  NULL (unlabelled)
```

### 4.2 M2020_GEO taxonomy — deliberately excluded

`m2020/labels/M2020_GEO/` uses a *different* 22-class geology vocabulary
(`label = 10^(base_type) + subtype`): `bedrock_massive`,
`bedrock_layered (angled/flat/unsure)`, `bedrock_conglomerate`,
`bedrock_holey`, `bedrock_unsure`, `float rock(s)_*` (8 subtypes),
`sand_dune`, `sand_ripples`, `sand_sand`, `pebbles`, `vein`, `hill/peak`, plus
`255 = NULL`. NASA marks it **beta** and ranks it last in data quality.
Mixing it with the NAV labels would be a label-space bug; the project loads
only NAV.

---

## 5. Label construction policies (verbatim from `info.md`)

* **Train** — "a cleaned and merged version of crowdsourced labels with a
  minimum agreement of 3 labelers and 2/3 agreement for each pixel. If a pixel
  does not meet these requirements, it is marked as NULL (unlabeled)."
* **Test** — "a merged version of expert-gathered labels with 100% agreement
  required on each pixel. Three different versions of the merge are provided…
  `min3` is the sparsest as it requires all 3 labelers to agree."
* Both sets have "distances further than 30 meters and the rover itself …
  masked; this is done to remove labeled pixels that don't make sense or are
  poor quality."
* MER labels are **merged but unmasked** in this release (changelog v0.3).

### Auxiliary mask products

| Token | Mission | Meaning |
|---|---|---|
| `MXY` | MSL | Rover mask — binary, `1` where rover hardware is visible |
| `MRL` | MER | Rover mask — same purpose |
| `RNG-30M` | MSL | 30 m range mask — binary, `1` beyond 30 m from the camera |
| `RNL-30M` | MER | 30 m range mask — same purpose |

MastCam images have **no** rover/range masks because those PDS products do not
exist for that camera.

---

## 6. File-name convention and the leakage problem

| Product | Pattern | Example |
|---|---|---|
| MSL NavCam image | `NLA_<ts>EDR_<...>.JPG` | `NLA_397586928EDR_F0010008AUT_04096M1.JPG` |
| MSL NavCam rover mask | `NLA_<ts>MXY_<...>.png` | `NLA_397586928MXY_F0010008AUT_04096M1.png` |
| MSL train label | `<image stem>.png` | `NLA_397586934EDR_F0010008AUT_04096M1.png` |
| MSL gold test label | `<stem>_merged.png` | `NLA_409036068EDR_F0051606NCAM00348M1_merged.png` |
| MSL MastCam image / label | `<id>.JPG` / `<stem>_<n>_merged.png` | `1150ML0052000010501746E01_XXXX.JPG` |
| MER image / train label / test label | `1n<ts>eff<...>.JPG` / `_merged<N>.png` / `_<n>_T0_merged.png` | `1n128367857eff0200p1512l0m1.JPG` |
| M2020 NavCam / MastCam image | `NLF_<...>.jpeg`, `ZL0_<...>.jpg` | `ZL0_0011_0667930092_064EBY_N0030000ZCAM00015_0340LUJ.jpg` |
| M2020 NAV / GEO label | `<stem>_merged<N>.png` | `..._0340LUJ_merged9.png` |

AI4Mars frames are captured **in sequence while the rover drives**, so two
consecutive frames overlap heavily. The **longest run of digits** in each name
is the observation timestamp, so `derive_group_key()` takes its first 7
characters:

```
NLA_397586928EDR_...  ->  3975869      ┐ same drive
NLA_397586934EDR_...  ->  3975869      ┘
NLA_397681339EDR_...  ->  3976813      different drive
```

`src/build_splits.py` assigns **whole groups** to a split, so adjacent frames
can never straddle the train/validation/test boundary. The script writes
`split_summary.json` containing the measured group overlap between every pair
of splits, which is the formal leakage check.

---

## 7. Acquisition routes implemented

| Route | Command | Transfer | Preserves NASA file names? |
|---|---|---|---|
| Official full archive | `python src/download_dataset.py --source zenodo` | 16.2 GB, resumable, MD5-verified | ✔ |
| Official archive, sampled | `python src/download_dataset.py --source zenodo-sample --max-images 300 --max-test 322` | 206 MB (1,852 files) | ✔ |
| Hugging Face parquet mirror | `python src/download_dataset.py --source huggingface --train-samples 500 --test-samples 322` | ~0.6 GB | ✘ |
| Kaggle mirror | `python src/download_dataset.py --source instructions` | ~16 GB | ✔ |

The sampled route is the one used for the measurements in this phase, because it
retains the original NASA product ids — which is a precondition for the
leakage-free split.

### What the sampled route actually transferred

| Step | Bytes | Note |
|---|---:|---|
| ZIP central directory (146,179 entries) | 34 MB | 5 HTTP range requests |
| 1,852 selected members (images, labels, masks, docs) | 206 MB | extracted via range requests |
| **Total** | **~240 MB** | vs **16.2 GB** for the whole archive |

---

## 8. Measured results

All figures below were produced by auditing **622 real NASA samples** (300
crowd-sourced training frames + all 322 expert "gold" test frames) extracted
from the official archive.

> This is the audit of the **first** acquisition, kept as the record of the
> analysis that started the project.  The dataset was later re-acquired and
> grown to **3 036** frames (2 714 crowd + 322 gold); §11 documents that
> history, and the statistics of the training split that is actually used are
> in the Phase-2 report §4.3.

### 8.1 Annotation integrity

| Check | Result |
|---|---|
| Samples audited | 622 (300 train + 322 expert test) |
| Image resolution | **1024 × 1024** for 100 % of images |
| Mask resolution | **1024 × 1024** for 100 % of masks |
| Labels missing | **0** |
| Unreadable files | **0** |
| Image/mask resolution mismatch | **0** |
| Masks containing invalid pixel values | **0** — only `0, 1, 2, 3, 255` ever occur |
| Masks with **no** annotated pixel at all | **8** |
| Unlabelled (NULL) pixels | 290,804,608 — **44.59 %** of all mask pixels |

The complete machine-readable audit is in
`outputs/reports/dataset_exploration_report.json`.

### 8.2 Class distribution

| Class | Pixels | % of pixels | Images containing it | % of images |
|---|---:|---:|---:|---:|
| Soil | 245,139,354 | **67.83 %** | 515 | **82.80 %** |
| Bedrock | 62,675,892 | 17.34 % | 216 | 34.73 % |
| Sand | 52,584,207 | 14.55 % | 193 | 31.03 % |
| Big Rock | 1,010,211 | **0.28 %** | 76 | 12.22 % |

**Pixel-level imbalance (max/min) = 242.66 ×**

### 8.3 What the imbalance means for the design

* *Big rock* occupies only **0.28 %** of annotated pixels. Plain cross-entropy
  will learn to ignore it, and a model can post a very high pixel accuracy
  while being useless for obstacle detection. The Phase-4 loss must therefore
  be **Dice-aware** and/or use **class weighting**.
* *Big rock* is nevertheless present in **12.2 %** of images — so the class is
  not unlearnable, it is merely spatially tiny.
* Nearly **44.6 %** of every mask is NULL (sky, distant terrain, the rover
  itself, anything the volunteers could not label confidently). The loss must
  **ignore index 255**, otherwise most of the model's capacity is spent
  learning to predict "nothing".

### 8.4 Leakage-free split (`official-test`, seed 42)

The split built from the **class-diverse acquisition** (see the addendum in
§11) with the strategy `official-test-stratified`:

| Split | Images | Collection groups | Overlap with other splits |
|---|---:|---:|---|
| Train | 2 446 | 1 604 | none |
| Validation | 268 | 179 | none |
| Test (expert gold) | 322 | 284 | none |

`split_summary.json` records `leakage_free: true`. 2 067 groups were assigned
as *blocks*, and many of them contain more than one frame — adjacent rover
images that overlap heavily. A naive random split would have placed
overlapping frames on both sides of the boundary and inflated the validation
score.

The first acquisition (300 crowd-sourced frames) produced the much smaller
268 / 32 / 322 split; it is kept in the Phase 3/4 report as the evidence for
the class-collapse diagnosis.

| Split | Images | Collection groups | Overlap with other splits |
|---|---:|---:|---|
| Train | 268 | 178 | none |
| Validation | 32 | 20 | none |
| Test (expert gold) | 322 | 284 | none |

---

## 8. Files created in Phase 1

| File | Purpose |
|---|---|
| `src/dataset_config.py` | Single source of truth: taxonomy, official label keys, label policies, palette, paths, verified archive tree |
| `src/archive_utils.py` | `HttpRangeFile` + remote-ZIP listing/extraction over HTTP range requests |
| `src/download_dataset.py` | Acquisition routes (Zenodo / Zenodo-sample / Hugging Face / manual instructions) |
| `src/dataset_index.py` | Uniform sample discovery for the v0.6 tree and the flat layout; manifests; group keys |
| `src/explore_dataset.py` | Phase-1 EDA: statistics, class imbalance, annotation QA, figures |
| `src/visualize.py` | Shared mask colouring and overlay helpers |
| `src/build_splits.py` | Reproducible, leakage-free, group-aware split with a formal leakage check |
| `notebooks/data_exploration.ipynb` | Guided walk-through with executable cells |
| `dataset/README.md` | Full dataset guide |
| `outputs/reports/ai4mars_archive_index_v0.6.json` | The verified ZIP index (146,179 entries) |
| `outputs/reports/dataset_exploration_report.json` | All measured audit statistics |
| `outputs/reports/class_distribution.csv` | Class-wise distribution table |
| `outputs/reports/dataset_manifest.csv` | Reproducible index of every audited sample |
| `outputs/figures/01…06_*.png` | Distribution, imbalance and sample-overlay figures |

---

## 9. How to reproduce

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt

# 0. sanity-check the project logic (no dataset, no network)
python tests/test_phase1.py

# 1. acquire real NASA data from the official archive (sampled route)
python src/download_dataset.py --source zenodo-sample --max-images 300 --max-test 322

# 2. audit it
python src/explore_dataset.py --root dataset/raw/ai4mars-sample

# 3. build the leakage-free split
python src/build_splits.py --root dataset/raw/ai4mars-sample --strategy official-test --seed 42

# 4. guided walk-through (already executed with real outputs)
jupyter lab notebooks/data_exploration.ipynb
```

**Expected output**

```
$ python src/explore_dataset.py --root dataset/raw/ai4mars-sample
Samples discovered       : 622
Samples with a label     : 622
Labels missing           : 0
Image/mask size mismatch : 0
Masks w/ invalid values  : 0
Masks with no annotation : 8
NULL pixels              : 290,804,608 (44.59% of all mask pixels)

class                 pixels    % pixels    images   % images
Soil             245,139,354     67.829%       515     82.80%
Bedrock           62,675,892     17.342%       216     34.73%
Sand              52,584,207     14.550%       193     31.03%
Big Rock           1,010,211      0.280%        76     12.22%
Pixel-level imbalance (max/min)      : 242.66
```

```
$ python src/build_splits.py --root dataset/raw/ai4mars-sample --strategy official-test --seed 42
Identified 482 independent collection groups
  train : 268 images, 178 groups
  val   :  32 images,  20 groups
  test  : 322 images, 284 groups
Leakage-free   : True
```

---

## 10. Common errors and solutions

| Symptom | Cause | Solution |
|---|---|---|
| `Transport error` / connection reset on Zenodo | Network interruption or proxy | Re-run — the sampled route restarts cheaply; the full route resumes from `*.part` |
| `MD5 mismatch` | Truncated download | Delete `dataset/raw/*.part` and re-run with `--force` |
| `No samples found under dataset/...` | Dataset not downloaded, or wrong `--root` | Run the acquisition step; list `dataset/raw` to confirm the folder name |
| Labels appear black-and-white | They *are* greyscale class ids | Render with `src/visualize.py::mask_to_color` |
| `cv2.imread` returns `None` | Unicode path on Windows | Use `Path.as_posix()` or read via PIL |
| Every sample reports `unlabelled` | Labels not extracted yet (the sampled route extracts folder-by-folder) | Wait for the extraction to finish; check `dataset/raw/ai4mars-sample/msl/ncam/labels/` |
| Validation accuracy implausibly high | Random split leaked adjacent rover frames | Always split with `src/build_splits.py` (group-aware) |
| Confusion between `M2020_GEO` and `NAV` labels | Different label spaces | `discover(..., taxonomy="NAV")` filters automatically |

---

## 11. Outcome

Phase 1 establishes that:

1. The dataset is **acquirable from an official, citable NASA source** with a
   script that needs as little as ~30 MB for structural inspection and ~0.2 GB
   for a real, usable training subset.
2. The annotation format is **fully understood** — a greyscale class-id image
   with five values, two binary auxiliary masks and a documented merge policy.
3. The data is **auditable** — every missing label, resolution mismatch,
   unexpected pixel value and empty mask is detected automatically and reported
   in `outputs/reports/dataset_exploration_report.json`.
4. The class distribution is **measured** (see §8 of the main README and
   `outputs/reports/class_distribution.csv`), confirming the expected strong
   imbalance with *big rock* as the rare minority class.
5. A **leakage-free, reproducible** split is enforced by group assignment with
   a formal overlap check.

Phase 2 can therefore proceed on a dataset whose structure, quality and
splitting strategy are fully known.

## 11. Addendum — class-diverse acquisition (added after the Phase-4 diagnosis)

The acquisition described above pulls the **first** frames of the archive,
which was fine for the Phase-1 audit but turned out to be **fatal for
training**.  The 268 training frames of that first sample contained only:

| Frame contains | Frames (of 268) |
|---|---:|
| soil | 252 |
| bedrock | **10** |
| sand | **22** |
| big rock | 23 |

while the expert "gold" test set contains bedrock in **205 of 322** frames
and sand in **170 of 322**.  The first training run therefore collapsed to
"soil everywhere" (bedrock and sand IoU = 0) and was evaluated on a
completely different distribution - see the Phase 3/4 report, §4.

### 11.1 The fix: let the labels choose the frames

The two file types have a very different price:

| Product | Median size | Whole set |
|---|---:|---:|
| MSL NavCam crowd **label** (`.png`) | **6 kB** | 103 MB for all 16 064 frames |
| MSL NavCam **EDR image** (`.JPG`) | 337 kB | **6.0 GB** for all 18 127 frames |

So the labels can be downloaded in full and used as a *screening* signal
before a single image is transferred.

`python src/download_dataset.py --source zenodo-diverse` does exactly that:

1. download **all** 16 064 crowd labels + the rover/range masks
   (156 MB, 52 587 files, including the already cached files),
2. decode every label locally and count the classes it contains,
3. bucket the **8 894 collection groups** by how many of the three rare
   classes they contain (soil only / one / two / three),
4. select a group-aware, mission-wide sample, preferring the rare buckets,
   with at most two frames per collection group,
5. download **only the images** of the selected frames.

Measured selection:

| Bucket | Frames selected |
|---|---:|
| 3 rare classes | 356 |
| 2 rare classes | +297 → 653 |
| 1 rare class | +249 → 902 |
| soil only | +281 → 1 183 |

The resulting sample is **not** a random sample of the mission: it is a
deliberately class-balanced one, which is the only way to train a model on a
class that occupies 0.3 % of the pixels.

### 11.1.1 Measured class content of the acquired sample

The downloader prints the measured content of the selected frames (1 183
crowd-labelled frames + the 322 expert gold frames, 760 collection groups):

| Class | Pixels | Share | Frames containing it |
|---|---:|---:|---:|
| Soil | 228 301 370 | 34.36 % | 583 |
| Bedrock | 314 863 628 | 47.39 % | 791 |
| Sand | 106 927 008 | 16.09 % | 573 |
| Big Rock | 14 379 901 | 2.16 % | 358 |

Compared with the first acquisition (93.2 % soil, bedrock in 10 of the 268
frames), the class balance of the *pixels* is now close to that of the expert
gold test set, and every rare class is present in hundreds of frames.

### 11.1.2 The natural prior of the mission, and a second acquisition

The class-diverse acquisition is **deliberately not a random sample**: it
over-represents the rare classes.  To know how far it distorts the mission,
`src/measure_priors.py` decodes **all 16 064** crowd labels and measures the
natural class prior:

| Class | Share of the annotated pixels | Share of the frames |
|---|---:|---:|
| Soil | 37.240 % | 49.36 % |
| Bedrock | 49.804 % | 64.45 % |
| Sand | 12.035 % | 33.61 % |
| Big Rock | 0.921 % | 13.86 % |

Two things follow from this measurement:

1. **The class-diverse sample is not "unnatural".**  Its pixel prior
   (soil 45.4 %, bedrock 39.2 %, sand 13.7 %, big rock 1.7 %) is *closer* to
   the expert gold prior (45.9 / 30.9 / 23.0 / 0.2 %) than the natural
   mission prior is — the total variation distance to the gold prior is
   **9.8 percentage points** for the class-diverse sample against
   **19.6 points** for the natural prior.  A "prior-matched" acquisition would
   therefore have moved the training distribution *away* from the test
   distribution.
2. **More data is still worth having.**  A second, purely random (mission
   representative) selection of 1 400 frames was therefore fetched with
   `--selection-file`; 141 of them were already on disk, so **1 259 new
   images / 410 MB** were transferred.  Its measured prior (soil 36.70 %,
   bedrock 48.73 %, sand 13.49 %, big rock 1.07 %) confirms the numbers above.

The union of the two acquisitions is the dataset this project trains on:

| Product | Frames | Collection groups |
|---|---:|---:|
| Crowd-sourced (MSL NavCam) | 2 714 | 1 783 |
| Expert "gold" test labels | 322 | 284 |
| **Total** | **3 036** | **2 067** |

### 11.2 Engineering notes

* The remote ZIP is read with HTTP range requests, so only the wanted members
  are transferred.  `archive_utils.extract_members` fetches an explicit list
  of members with a small thread pool, one HTTP handle per worker, a global
  request throttle and an exponential back-off for Zenodo's HTTP 429 answers.
* The range block size for member extraction is 1 MiB, not the 4 MiB used for
  the central directory: the EDR images are ~337 kB, so a 4 MiB block would
  move four times more data than necessary.
* The archive index (146 179 entries) is cached in
  `outputs/reports/ai4mars_archive_index_v0.6.json` and re-used, so a second
  acquisition run does not pay the 34 MB / ~90 s index read again.

---

*Prepared for academic submission. All dataset facts are quoted from NASA's
own `info.md`, `changelog.md` and `label_keys.json`, which were extracted from
the official archive. All numerical results are measured by the scripts in
`src/`.*
