# Phase 6/7 Report — The Application and the Command-Line Tool

**Project:** Mars Terrain Segmentation Using Deep Learning and U-Net Architecture
**Phase:** 6 and 7 of 9
**Status:** Complete — the application and the CLI are verified by
`tests/test_phase6.py` and by a measured latency benchmark.

> **A hazard that was found and fixed during this build.**  The first version
> of the application test checked the "no checkpoint" behaviour by *moving the
> real checkpoints out of the folder and back*.  While the final training run
> was writing to `models/unet_baseline_best.keras`, that test restored an
> older copy of the file over the newer one.  The test now points the
> application at an empty folder through `MARS_MODELS_DIR` and never touches
> the real checkpoints — see §2.5.

---

## 1. What these phases are for

Phases 3–5 produced a network and a *number*.  A number nobody can use is a
number nobody has.  Phases 6 and 7 turn the model into two things a user can
actually touch:

| Phase | Deliverable | Entry point |
|---|---|---|
| **6** | A **Streamlit web application** — upload a Mars frame, get a terrain mask | `app/app.py` |
| **7** | A **command-line tool** — segment a file or a whole split from a shell | `src/predict.py` |

Both are **thin layers over one shared implementation**.  The preprocessing,
the network, the label-prior correction and the palette live in
`src/inference.py`, `src/preprocessing.py`, `src/model.py` and
`src/visualize.py`; the application and the CLI only *call* them.

That is a deliberate architectural decision, and it is the reason the numbers
in the Phase-5 report are trustworthy: **the application cannot show a
prediction that was never measured**, because it is produced by literally the
same function.

```
                    ┌──────────────────────────────────────┐
   NASA frame ─────►│ src/preprocessing.py  (resize+norm)  │
                    └──────────────┬───────────────────────┘
                                   ▼
                    ┌──────────────────────────────────────┐
                    │ src/inference.py                     │
                    │   model_probabilities()  (+ TTA)     │
                    │   masks_from_probabilities()          │
                    │     ← + class_bias (label shift)     │
                    └──────────────┬───────────────────────┘
                                   ▼
                         class-id mask (0..3)
                            ╱             ╲
                           ▼               ▼
                 app/app.py          src/predict.py
                 (Phase 6)           (Phase 7)
```

---

## 2. Phase 6 — the Streamlit application

### 2.1 What the user sees

```bash
streamlit run app/app.py
```

| Panel | Content |
|---|---|
| **Sidebar → Model** | The checkpoint that was loaded, the working resolution, the normalisation, the number of classes and — when the calibration file exists — a note that the label-prior correction is **applied** |
| **Sidebar → Run** | When more than one trained run exists, a selector; the most recently **finished** run is the default (a run is finished when its training config is written, which happens at the end of the training) |
| **Sidebar → Input** | *Upload a file* (JPG / PNG / BMP / TIFF) or *Use a sample frame* (any frame of the processed test split) |
| **Sidebar → Display** | The overlay transparency (0–1) and a switch for the overlay itself |
| **Main → Result** | The original frame next to the colourised predicted mask, and the overlay below them |
| **Main → Predicted class distribution** | A table (class, id, pixel count, share) and a bar chart |
| **Main → Download** | The mask as a greyscale **class-id** PNG and as a **coloured** PNG in the project palette |
| **Main → Legend** | The fixed palette with the physical meaning of every class |

### 2.2 The checkpoint decides its own resolution

`models/preprocessing_config.json` is written by the training script at the
**end** of a run.  While a new run is training, that file still describes the
*previous* run — and if the two were trained at different resolutions, the
application would feed the network tensors of the wrong size.

The checkpoint is the authority on its own geometry, so `src/inference.py`
reads the model's input shape and, when the config disagrees, **uses the
checkpoint's resolution and warns**:

```
[inference] WARNING: unet_baseline_best.keras expects 128x128 px but the
preprocessing config says 256x256 px. Using the checkpoint's resolution.
```

This is not a theoretical concern: it happened during this very build, when
the application test ran while the 128 × 128 retrain was still going.

### 2.3 The one rule

> The app **never re-implements the preprocessing**.

`app/app.py` calls `src.inference.predict_array`, and `src/evaluate.py`
scores `src.inference.predict_batch` — the same function on a batch instead
of a single image.  Both load the checkpoint through
`src.inference.load_bundle`, which reads the resolution and the normalisation
from `models/preprocessing_config.json`, so the application cannot drift away
from the trainer.

The palette is imported from `src/dataset_config.py` and `src/visualize.py`,
so the colours in the app, in the CLI output and in the report are the same
colours by construction.

### 2.4 The calibration is visible, not hidden

The label-prior correction of the Phase-5 report changes what the user sees,
so the app must not apply it silently.  The sidebar states it explicitly:

```
- label-prior correction: **applied** — the per-class offsets that
  compensate for the difference between the crowd and the expert
  annotation conventions
```

If `models/unet_baseline_calibration.json` is absent, the line is simply not
shown and the app predicts with the raw network output.  The CLI does the
same (`calibration: label-prior correction applied`).

### 2.5 Failure behaviour

| Situation | What the app does |
|---|---|
| No checkpoint in `models/` | Shows `No trained model found.`, prints the exact error and the command that fixes it — **it does not crash** |
| The preprocessing config and the checkpoint disagree | Uses the **checkpoint's** resolution and writes a warning to the log |
| Unsupported upload type | Rejects it with the list of accepted types |
| Undecodable upload | Reports that the file could not be decoded |
| Image smaller than 64 × 64 px | Rejected — there is no usable texture at that size |
| No processed test frames | Tells the user to run the download and split steps first |

The environment variable `MARS_MODELS_DIR` points the application at a
different models folder.  The headless test uses it to check the
"no checkpoint" behaviour **without ever moving, deleting or rewriting the
real checkpoints** — a training run could be writing to them at the same
moment.

---

## 3. Phase 7 — the command-line tool

### 3.1 Usage

```bash
# a single file
python src/predict.py --image path/to/frame.jpg

# a whole split, first 10 frames
python src/predict.py --split test --limit 10 --out outputs/predictions

# machine-readable output
python src/predict.py --split test --limit 10 --json

# just the class-id mask, no coloured PNG
python src/predict.py --image frame.jpg --no-color

# measure the latency
python src/predict.py --benchmark 50
```

### 3.2 What it writes

For every frame two files are written into `--out` (default
`outputs/predictions`), and the mask always has the **original resolution of
the input frame**: the network works at 128 × 128 and the mask is resized
back with nearest-neighbour interpolation, so class boundaries are never
blurred into new values.

### 3.3 The two PNGs

The written masks come in two flavours, and they answer different questions:

| File | Question it answers |
|---|---|
| `<stem>_classes.png` | *What class is this pixel?* — greyscale, one value per pixel: `0` soil, `1` bedrock, `2` sand, `3` big rock. This is the **machine** output: it can be fed straight into a planner without knowing the palette. |
| `<stem>_coloured.png` | *What does it look like?* — the same mask in the project palette. This is the **human** output. |

### 3.4 What the percentages mean — and what they do not

The class distribution shown by the application and the class distribution in
the Phase-5 report are measured over **different pixel sets**, and the
difference is deliberate.

| | Pixel set | Why |
|---|---|---|
| **The application** | **every pixel of the frame** | A planner wants to know what fraction of the ground it can see is a boulder — including the parts the NASA annotators never labelled. |
| **The evaluation** | **only the labelled pixels** | The NULL pixels (rover hardware, terrain beyond 30 m) carry no ground truth, so including them would let the model score points on pixels nobody annotated. |

The same frame makes the difference visible.  The sample frame
`NLA_409036068EDR_F0051606NCAM00348M1` is segmented by the application as

| Class | Share of the **whole frame** (the app) | Share of the **labelled pixels** (the report) |
|---|---:|---:|
| Soil | 5.43 % | 8.92 % |
| Bedrock | 59.16 % | 71.73 % |
| Sand | 26.15 % | 7.04 % |
| Big Rock | 9.26 % | 12.31 % |

The application counts 1 048 576 pixels (the full 1024 × 1024 frame); the
evaluation counts only the pixels that carry an expert label.  Both numbers
are correct for their purpose, and neither is comparable with the other
without this note.

> **This frame is also a good example of where the model is weak.**  The
> experts label **no** big rock in it, and the model marks 12.31 % of the
> labelled area as big rock.  Its mean IoU on this single frame is 25.92 %,
> far below the 53.88 % of the whole test set — a per-frame score can be
> much worse than the average, and the per-frame numbers are in
> `outputs/reports/unet_baseline_evaluation_report.json`.

### 3.5 The text output

```
checkpoint : models\unet_baseline_best.keras
resolution : 128x128
calibration: label-prior correction applied

MSL_NCAM_0001234  (1024x1024 px)
    soil     : 45.31 %
    bedrock  : 28.74 %
    sand     : 24.02 %
    big_rock :  1.93 %
    -> outputs\predictions\MSL_NCAM_0001234_classes.png
    -> outputs\predictions\MSL_NCAM_0001234_coloured.png
```

With `--json` the same information is emitted as a JSON array — one object
per frame with the image size, the class distribution in percent and the
paths of the written files.

---

## 4. Measured inference latency

<!--RUNTIME-->
The latency below was measured on **50 frames** of the `train` split with `python src/predict.py --benchmark 50`, using the exact code path the application calls (`src/inference.predict_array`).

| Quantity | Measured |
|---|---:|
| Model input resolution | 128 × 128 px |
| Source frame resolution | 1024 × 1024 px |
| First call (graph initialisation) | 678.3 ms |
| Latency, mean | **79.5 ms** |
| Latency, median | 78.9 ms |
| Latency, 95th percentile | 84.1 ms |
| Latency, fastest / slowest | 72.9 ms / 87.0 ms |
| Throughput | **12.59 images/second** |
| Test-time augmentation | off |
| Label-prior correction | applied |
<!--/RUNTIME-->

---

## 5. What is verified, and how

| Property | Verified by |
|---|---|
| The application script is syntactically valid | `tests/test_phase6.py::test_app_script_has_no_syntax_error` |
| The application runs without raising | `tests/test_phase6.py::test_app_runs_without_exceptions` |
| The application really segments a frame and shows the mask, the distribution table and both download buttons | `tests/test_phase6.py::test_app_segments_a_sample_frame` |
| The application explains a missing checkpoint instead of crashing | `tests/test_phase6.py::test_app_reports_a_missing_checkpoint_instead_of_crashing` |
| The models folder can be redirected, so the test never touches the real checkpoints | `tests/test_phase6.py::test_the_models_folder_can_be_overridden` |
| The calibration file is picked up, and a broken one does not stop the app | `tests/test_phase5.py::test_load_calibration_reads_the_offsets` |
| The run name — and therefore the calibration — is derived from the checkpoint itself | `tests/test_phase5.py::test_run_name_is_derived_from_the_checkpoint` |
| With several runs, the default checkpoint is the most recently **finished** one | `tests/test_phase5.py::test_the_most_recently_finished_run_is_the_default` |
| The label-prior offset is added to the log-probabilities **before** the argmax | `tests/test_phase5.py::test_masks_from_probabilities_applies_the_class_bias` |
| The CLI writes the class ids unchanged and the coloured mask in the project palette | `tests/test_phase5.py::test_save_mask_writes_the_class_ids_and_the_coloured_png` |
| The CLI reports a share for every class, including the ones it never predicted | `tests/test_phase5.py::test_describe_distribution_reports_every_class` |

The Streamlit tests use the `AppTest` harness, which runs the application
script headlessly — no browser, no server, no screenshots.  They are skipped
automatically when Streamlit is not installed or when no checkpoint is
available, so a fresh clone never fails because of them.

The whole suite can be run with a single command:

```bash
python tests/run_all.py
```

---

## 6. Files created in Phases 6 and 7

| File | Purpose |
|---|---|
| `app/app.py` | The Streamlit application |
| `app/README.md` | A short user-facing description of the application |
| `src/predict.py` | The command-line segmentation tool and the latency benchmark |
| `tests/test_phase6.py` | The headless application tests |
| `tests/run_all.py` | Runs every phase of the test suite in one command |

---

## 7. How to reproduce

```bash
# 1 — the application
streamlit run app/app.py

# 2 — the command-line tool
python src/predict.py --split test --limit 3 --out outputs/predictions

# 3 — the measured latency
python src/predict.py --benchmark 50

# 4 — inject the measured numbers into this report
python src/build_reports.py --run-name unet_baseline
```

---

## 8. Known limitations

* **The mask is produced at 128 × 128** and resized to the original
  resolution.  A boulder that covers fewer pixels than one 128 × 128 cell
  cannot be recovered.  The Phase-5 report quantifies exactly what this
  costs in the big-rock class.
* **The classes are the four AI4Mars classes.**  The model does not know
  about "uninteresting rock", "sky", "instrument shadow" or any of the other
  distinctions a real rover planner would want; everything that is not soil,
  bedrock, sand or big rock is a big rock.
* **There is no uncertainty estimate.**  The network's softmax is not
  calibrated for *epistemic* uncertainty, and the label-prior correction of
  the Phase-5 report changes the decision rule without changing that fact.
* **A prediction is not a safety decision.**  The measured big-rock recall
  and precision in the Phase-5 report are the numbers that matter for any
  deployment; a human must remain in the loop.
