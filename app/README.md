# Web Application — Phase 6

The interactive **Streamlit** application for this project lives in
`app/app.py` and is delivered together with the trained U-Net checkpoint.

```bash
streamlit run app/app.py
```

## What it does

| Feature | Description |
|---|---|
| **Image upload** | JPG / PNG / BMP / TIFF, validated for type, readability and a minimum size (64×64 px) |
| **Demo mode** | Segment any frame of the processed test split without uploading anything |
| **Run selection** | When several trained runs exist, the sidebar lists them and the most recently finished one is the default |
| **Terrain segmentation** | Runs the trained U-Net and returns the class-id mask (`0` soil, `1` bedrock, `2` sand, `3` big rock) |
| **Side-by-side view** | The original frame next to the colourised predicted mask |
| **Overlay** | The mask blended over the picture with an adjustable transparency |
| **Class distribution** | The predicted percentage of every terrain class, as a table and a bar chart |
| **Download** | The mask as a greyscale class-id PNG *and* as a coloured PNG in the project palette |
| **Legend** | The fixed palette with the physical meaning of every class |

## Design rules

* The app **never re-implements the preprocessing**.  It calls
  `src/inference.predict_array`, which is the exact code path used by
  `src/evaluate.py`, so a prediction shown in the app is bit-for-bit the
  prediction that was scored in the evaluation report.
* The palette and the class descriptions come from `src/dataset_config.py`
  and `src/visualize.py`, so the app can never disagree with the trainer or
  with the figures in the report.
* If no checkpoint is present the app explains how to create one instead of
  crashing.
* **The checkpoint decides its own resolution.**  `models/preprocessing_config.json`
  is written by the training script at the *end* of a run, so it can briefly
  be out of date while a new run is training.  When the config and the
  checkpoint disagree, the app uses the checkpoint's input shape and says so
  in the log — a wrong resolution would make every prediction meaningless.
* The models folder can be moved with the environment variable
  `MARS_MODELS_DIR`, which is what the headless test uses to check the
  behaviour without a trained model (without ever touching the real
  checkpoints).
* **The percentages are over the whole frame.**  The class distribution the
  app shows counts every pixel of the image, while the evaluation report
  counts only the pixels that carry an expert label (the rover silhouette
  and the terrain beyond 30 m are marked NULL and are excluded from the
  scores).  Both are correct for their purpose; the comparison is in
  `../docs/PHASE6_7_APPLICATION_AND_INFERENCE_REPORT.md` §3.4.

## Files

| File | Purpose |
|---|---|
| `app/app.py` | The Streamlit application |
| `models/unet_baseline_best.keras` | The trained checkpoint (produced by `src/train.py`) |
| `models/preprocessing_config.json` | The resolution/normalisation the checkpoint was trained with |
| `models/unet_baseline_training_config.json` | The architecture and hyper-parameters of the run |
| `models/unet_baseline_calibration.json` | The label-prior correction applied to every prediction (produced by `src/calibrate.py`) |

The calibration file is **optional**: when it is present the app applies the
per-class log-prior offsets and says so in the sidebar; when it is absent the
app predicts with the raw network output.

## Requirements

`streamlit` (already listed in `requirements.txt`) and the TensorFlow stack
used for training.  On a CPU-only machine the first prediction takes a few
seconds; afterwards the model is cached in the Streamlit session.
