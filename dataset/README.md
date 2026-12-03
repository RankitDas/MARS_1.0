# NASA AI4Mars — Dataset Guide

This folder is the **data root** of the project. It is deliberately kept out of
Git (see `../.gitignore`): the official archive is 16.2 GB and must never be
committed.

---

## 1. What the dataset actually is

| Item | Value |
|---|---|
| Full name | **AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars** |
| Publisher | NASA Jet Propulsion Laboratory (JPL) / California Institute of Technology |
| Landing page (NASA) | <https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars> |
| Download (Zenodo) | <https://zenodo.org/records/15995036> (DOI `10.5281/zenodo.15995036`) |
| Parquet mirror | <https://huggingface.co/datasets/hassanjbara/AI4MARS> |
| Kaggle mirror | <https://www.kaggle.com/datasets/yash92328/ai4mars-terrainaware-autonomous-driving-on-mars> |
| Paper | Swan et al., *AI4MARS*, CVPR Workshops 2021 — DOI `10.1109/CVPRW53098.2021.00226` |
| Labels created via | <https://www.zooniverse.org/projects/hiro-ono/ai4mars> (citizen science) |
| Licence | CC BY 4.0 (Zenodo record) |

Scale (as published by NASA):

| Split | Images | Labels |
|---|---|---|
| MSL / Curiosity (NAVCAM + Mastcam) | ~26 K | ~242 K |
| MER / Opportunity + Spirit (NAVCAM) | ~9 K | ~84 K |
| Expert-annotated "gold" test set | — | ~1.5 K |
| **Total (v0.6 merged release)** | **~50 K images** | **~425 K merged labels** |

Each image was labelled by roughly 5–10 volunteers on Zooniverse. The ~1.5 K
*test* labels were drawn by NASA rover planners and scientists — they are the
scientifically meaningful benchmark.

---

## 2. Official archive layout

`ai4mars-dataset-merged-0.6.zip` — **16.2 GB**, MD5 `daf80a86021253292e6c425f97baa5c6`.
The tree below was **read directly out of the ZIP central directory over HTTP
range requests** (146,179 entries, ~30 MB transferred instead of 16.2 GB) and
is therefore verified, not copied from a third-party description:

```
ai4mars-dataset-merged-0.6/
├── info.md                     ← official documentation (taxonomy + policies)
├── changelog.md                ← version history and data-quality ranking
├── TODO.md
├── label_keys.json             ← machine-readable NAV + M2020_GEO label keys
│
├── msl/                        Curiosity (MSL)
│   ├── NOTE.txt
│   ├── ncam/                   grey-scale NavCam (stereo, used for driving)
│   │   ├── images/
│   │   │   ├── edr/            18,127  .JPG   raw EDR images
│   │   │   ├── mxy/            18,097  .png   rover masks
│   │   │   └── rng-30m/        18,096  .png   30 m range masks
│   │   └── labels/
│   │       ├── train/          16,064  .png   merged crowd-sourced labels
│   │       └── test/
│   │           ├── masked-gold-min1-100agree/   322  expert labels
│   │           ├── masked-gold-min2-100agree/   322  expert labels
│   │           └── masked-gold-min3-100agree/   322  expert labels
│   └── mcam/                   colour MastCam (science / operator use)
│       ├── images/              9,099  .JPG
│       └── labels/train/        9,099  .png   (no rover/range masks exist)
│
├── mer/                        Spirit + Opportunity (MER)
│   ├── NOTE.txt                (file-name prefix 1 = Opportunity, 2 = Spirit)
│   ├── images/
│   │   ├── eff/                16,300  .JPG
│   │   └── test/                  204  .JPG
│   └── labels/
│       ├── train/merged-unmasked/  8,507  .png
│       └── test/
│           ├── masked-gold-min1-100agree/  204
│           ├── masked-gold-min2-100agree/  204
│           ├── masked-gold-min3-100agree/  205
│           └── raw_unmerged/            559  (uncleaned — for noise studies only)
│
└── m2020/                      Perseverance (Mars 2020)
    ├── images/
    │   ├── HAFIQ/               2,122  .jpeg   (older NavCam naming)
    │   ├── mcam/               11,369  .jpg
    │   └── ncam/                4,573  .jpeg/.jpg
    └── labels/
        ├── NAV/                 3,827  .png   ← 4-class traversability labels
        └── M2020_GEO/
            ├── mcam/            6,355  .png   ← 22-class geology labels (beta)
            └── ncam/            2,153  .png
```

> **This project uses the `NAV` (4-class) taxonomy only.** The `M2020_GEO`
> labels use a different, 22-class geology vocabulary and must never be mixed
> with the NAV labels.

### File-name convention

| Product | Pattern | Example |
|---|---|---|
| MSL NavCam image | `NLA_<ts>EDR_<...>.JPG` | `NLA_397586928EDR_F0010008AUT_04096M1.JPG` |
| MSL NavCam rover mask | `NLA_<ts>MXY_<...>.png` | `NLA_397586928MXY_F0010008AUT_04096M1.png` |
| MSL NavCam range mask | `NLA_<ts>RNG_<...>.png` | `NLA_397586928RNG_F0010008AUT_04096M1.png` |
| MSL train label | `<same stem as image>.png` | `NLA_397586934EDR_F0010008AUT_04096M1.png` |
| MSL gold test label | `<stem>_merged.png` | `NLA_409036068EDR_F0051606NCAM00348M1_merged.png` |
| MSL MastCam image | `<id>.JPG` | `1150ML0052000010501746E01_XXXX.JPG` |
| MSL MastCam label | `<stem>_<n>_merged.png` | `1150ML0052000010501746E01_XXXX_15033_merged.png` |
| MER image | `1n<ts>eff<...>.JPG` | `1n128367857eff0200p1512l0m1.JPG` |
| MER train label | `<stem>_merged<N>.png` | `1n128367857eff0200p1512l0m1_merged6.png` |
| MER test label | `<stem>_<n>_T0_merged.png` | `1n129697839eff0338p1931l0m1_16165_T0_merged.png` |
| M2020 NavCam image | `NLF_<...>.jpeg` | `NLF_0002_0667130166_842EBY_N0010052AUT_04096_00_0LLJ.jpeg` |
| M2020 NAV label | `<stem>_merged<N>.png` | `NLF_0009_0667755636_926ECM_N0030000NCAM05000_01_295J_merged60.png` |
| M2020 MastCam image | `ZL0_<...>.jpg` | `ZL0_0011_0667930092_064EBY_N0030000ZCAM00015_0340LUJ.jpg` |
| M2020 GEO label | `<stem>_merged<N>.png` | `ZL0_0011_0667930092_064EBY_N0030000ZCAM00015_0340LUJ_merged9.png` |

The **longest run of digits** in each name is the observation timestamp. This
is what makes **group-aware splitting** possible (see `../src/build_splits.py`):
consecutive frames from one drive share a timestamp prefix and must never be
split across train/val/test.

### Auxiliary mask products (from `info.md`)

| Token | Meaning |
|---|---|
| `MXY` | MSL rover mask — binary, `1` where rover hardware is visible |
| `MRL` | MER rover mask — same purpose |
| `RNG-30M` | MSL 30 m range mask — binary, `1` beyond 30 m from the camera |
| `RNL-30M` | MER 30 m range mask — same purpose |

> MastCam images have **no** rover or range masks, because those data products
> do not exist for that camera.

---

## 3. Annotation format

Masks are **greyscale PNG** files (sometimes stored as a 3-channel PNG whose
channels are identical). The raw pixel value *is* the class id:

| Raw value | Official key | Class | Meaning |
|---:|---|---|---|
| `0` | `soil` | **Soil** | Loose regolith — fine dust and pulverised rock |
| `1` | `bedrock` | **Bedrock** | Consolidated exposed rock — outcrops, slabs, cliff faces |
| `2` | `sand` | **Sand** | Accumulated loose sand — dunes, drifts, ripples |
| `3` | `big rock` | **Big Rock** | Large boulders / embedded outcrops that block the rover |
| `255` | `null` | **NULL** | No annotation for this pixel (ignored by the loss) |

Because the value range `0…3` is so small, a label PNG looks almost black and
white to the naked eye. That is expected — always visualise masks with the
palette in `../src/visualize.py`.

> **Important:** the *stored* values (0, 1, 2, 3) are **not** the colours you
> see. The display colours (soil `#D9A441`, bedrock `#8C6D46`, sand `#E7C87A`,
> big rock `#C1443A`) live in `src/dataset_config.py` / `src/visualize.py`.

### Auxiliary masks

* **Rover mask (`MXY` for MSL, `MRL` for MER)** — binary, `1` where the rover
  hardware is visible. Those pixels must not be used for training: the model
  would otherwise learn the rover's own shape.
* **Range mask (`RNG-30M` for MSL, `RNL-30M` for MER)** — binary, `1` beyond
  30 m from the camera. The NASA pipeline masks these out because distant
  terrain is too small to classify reliably and is irrelevant for
  traversability.

### How the labels were produced (verbatim facts from `info.md`)

* **Train** — "a cleaned and merged version of crowdsourced labels with a
  minimum agreement of 3 labelers and 2/3 agreement for each pixel. If a pixel
  does not meet these requirements, it is marked as NULL (unlabeled)."
* **Test** — "a merged version of expert-gathered labels with 100% agreement
  required on each pixel. Three different versions of the merge are provided…
  `min3` is the sparsest as it requires all 3 labelers to agree."
* In both cases "distances further than 30 meters and the rover itself are
  masked; this is done to remove labeled pixels that don't make sense or are
  poor quality."
* MER labels are **merged but unmasked** in this release (changelog v0.3).

### The M2020_GEO taxonomy — do not mix it with NAV

`m2020/labels/M2020_GEO/` uses a *different*, 22-class geology vocabulary
(`label = 10^(base_type) + subtype`): `bedrock_massive`, `bedrock_layered
(angled/flat/unsure)`, `bedrock_conglomerate`, `bedrock_holey`,
`bedrock_unsure`, `float rock(s)_*`, `sand_dune`, `sand_ripples`, `sand_sand`,
`pebbles`, `vein`, `hill/peak`, plus `255 = NULL`. NASA marks it **beta**.
This project trains on the 4-class NAV problem only.

---

## 4. Reproducible folder layout used by this project

```
dataset/
├── raw/                  # downloaded archives + extracted official tree  (git-ignored)
│   ├── ai4mars-dataset-merged-0.6.zip
│   └── ai4mars-dataset-merged-0.6/msl/...
├── interim/              # scratch space for intermediate conversions       (git-ignored)
├── processed/            # final leakage-free split                        (git-ignored)
│   ├── train/{images,labels,rover_masks,range_masks}/
│   ├── val/{images,labels,rover_masks,range_masks}/
│   ├── test/{images,labels,rover_masks,range_masks}/
│   ├── split_manifest.csv
│   └── split_summary.json
├── sample_subset/        # small materialised sample for quick starts     (git-ignored)
│   ├── train/{images,labels,rover_masks,range_masks}/
│   └── test_min1/{images,labels,rover_masks,range_masks}/
└── README.md             # this file
```

Every script writes a **manifest** (CSV/JSON) that lists each sample with its
absolute path and group key. Re-running the scripts with the same seed
reproduces exactly the same split — this is what makes the results in the
project report verifiable.

---

## 5. How to obtain the data

```bash
# Option A - official NASA/JPL archive (recommended for the final report)
python src/download_dataset.py --source zenodo
#    -> resumes, verifies MD5 (daf80a86021253292e6c425f97baa5c6), extracts

# Option B - same archive, but only a few hundred files (fast, small download)
python src/download_dataset.py --source zenodo-sample --max-images 200

# Option B2 - class-diverse sample (RECOMMENDED for training)
python src/download_dataset.py --source zenodo-diverse --max-images 1400 --max-test 322
#    -> downloads every crowd label (6 kB each), screens them for class
#       diversity and then fetches only the images that are worth having

# Option C - Hugging Face parquet mirror (convenient, ~6.5 GB for everything)
python src/download_dataset.py --source huggingface --train-samples 500 --test-samples 322

# Option D - just print the manual instructions
python src/download_dataset.py --source instructions
```

---

## 6. Verify the data (Phase 1 EDA)

```bash
python src/explore_dataset.py --root dataset/raw/ai4mars-sample
```

Produces, in `outputs/`:

* `reports/dataset_exploration_report.json` — counts, class distribution, annotation problems
* `reports/class_distribution.csv` — the class-wise table
* `reports/dataset_manifest.csv` — the reproducible index of every sample
* `figures/01_class_distribution_by_pixel.png`
* `figures/02_class_distribution_by_image.png`
* `figures/03_sample_image_mask_overlay.png`
* `figures/04_mask_value_histogram.png`
* `figures/05_image_resolution_distribution.png`
* `figures/06_null_pixel_fraction.png`

### Measured results (622 real NASA samples)

> These are the numbers of the **original Phase-1 audit**, i.e. of the first
> acquisition (300 crowd-sourced frames + the 322 expert gold frames).  They
> are kept as the record of the audit that started the project.  The dataset
> was later re-acquired and grown to **3 036** frames (2 714 crowd + 322
> gold); the statistics of the training split that is actually used are in
> `../docs/PHASE2_PREPROCESSING_REPORT.md` §4.3 and the class prior of all
> 16 064 crowd labels is in `../docs/PHASE1_DATASET_REPORT.md` §11.1.2.

| Check | Result |
|---|---|
| Samples audited | 622 (300 crowd-sourced train + 322 expert gold test) |
| Image / mask resolution | 1024 × 1024 for 100 % of samples |
| Labels missing | 0 |
| Image/mask resolution mismatch | 0 |
| Masks with invalid pixel values | 0 (only `0,1,2,3,255` ever occur) |
| Masks with no annotated pixel at all | 8 |
| NULL (unlabelled) pixels | 290,804,608 — 44.59 % |

| Class | Pixels | % of pixels | Images | % of images |
|---|---:|---:|---:|---:|
| Soil | 245,139,354 | 67.83 % | 515 | 82.80 % |
| Bedrock | 62,675,892 | 17.34 % | 216 | 34.73 % |
| Sand | 52,584,207 | 14.55 % | 193 | 31.03 % |
| Big Rock | 1,010,211 | **0.28 %** | 76 | 12.22 % |

**Pixel-level imbalance (max/min) = 242.66 ×**

### Leakage-free split

```bash
python src/build_splits.py --root dataset/raw/ai4mars-sample \
    --strategy official-test-stratified --seed 42 --clean
```

| Split | Images | Collection groups | Overlap |
|---|---:|---:|---|
| Train | 2 446 | 1 604 | none |
| Validation | 268 | 179 | none |
| Test (expert gold) | 322 | 284 | none |

`split_summary.json` records `leakage_free: true`. 2 067 groups were assigned as
blocks; many of them contain more than one frame (adjacent, heavily overlapping
rover images). A naive random split would have leaked those overlaps across
the split boundary.

The strategy `official-test-stratified` splits the groups **inside each class
stratum** (how many of the three rare classes the group contains), so the
validation set contains the rare classes as well. The first acquisition
(`--source zenodo-sample`, 300 frames) produced the much smaller 268 / 32 / 322
split; it is documented in `../docs/PHASE1_DATASET_REPORT.md` §8.4 and §11.

---

## 7. Citation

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
