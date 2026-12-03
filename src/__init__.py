"""
Mars Terrain Segmentation Using Deep Learning and U-Net Architecture
====================================================================

Phase 1 package: dataset configuration, acquisition, indexing and auditing.

Modules
-------
``dataset_config``   Single source of truth: classes, palette and paths.
``archive_utils``    HTTP-range reader that makes the 16 GB NASA ZIP practical.
``download_dataset`` Acquisition routes (Zenodo / Zenodo-sample / Hugging Face).
``dataset_index``    Uniform sample discovery + reproducible manifests.
``explore_dataset``  Phase-1 EDA: statistics, imbalance and annotation QA.
``measure_priors``   Class prior of the crowd labels + mission-wide sampling.
``visualize``        Shared mask colouring and overlay helpers.
``build_splits``     Leakage-free, group-aware train/val/test split.

Phase 2 (preprocessing and input pipeline)

``preprocessing``    Framework-agnostic preprocessing + augmentation pipeline.
``data_loader``      Keras Sequence and tf.data pipelines over the split.

Phase 3-4 (model and training)

``model``            The U-Net architecture (attention gates, batch norm).
``losses``           Masked cross-entropy, soft Dice and their combination.
``metrics``          Masked accuracy / IoU / Dice and the confusion matrix.
``train``            The reproducible training script.

Phase 5-7 (evaluation, application, inference)

``inference``        Loading a checkpoint and predicting masks.
``evaluate``         Scoring the model on the held-out test split.
``calibrate``        Cross-validated label-prior correction (label shift).
``predict``          Command-line segmentation of single images.
``build_reports``    Fills the measured tables into the phase reports.
"""

__version__ = "0.5.0"
__phase__ = "7 - application and inference"
