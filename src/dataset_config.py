"""
dataset_config.py
=================
Single source of truth for everything that describes the NASA AI4Mars dataset.

This module is deliberately dependency-light (standard library only) so that it
can be imported from notebooks, training scripts, the Streamlit app and the
Phase-1 exploration scripts without pulling in TensorFlow.

Why a config module?
--------------------
The AI4Mars label encoding is *not* the same as the "class index" used by a
neural network.  The dataset stores labels as greyscale PNG images whose pixel
values are:

    0   -> soil
    1   -> bedrock
    2   -> sand
    3   -> big rock
    255 -> NULL / "no label" (ignore this pixel during training)

Keeping the mapping in ONE place guarantees that the preprocessing pipeline,
the training code, the evaluation code and the Streamlit app all agree on what
"class 2" means.  A mismatch here is the single most common source of
"my model learns but the visualisations are nonsense" bugs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# 1. Official provenance
# ---------------------------------------------------------------------------
# The dataset is published by NASA Jet Propulsion Laboratory (JPL).
# The canonical landing page is the NASA Open Data Portal record, which in turn
# points at the Zenodo deposit that holds the actual files.

NASA_OPEN_DATA_URL = (
    "https://data.nasa.gov/dataset/"
    "ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars"
)
ZENODO_RECORD_URL = "https://zenodo.org/records/15995036"
CVPRW_PAPER_URL = (
    "https://openaccess.thecvf.com/content/CVPR2021W/AI4Space/papers/"
    "Swan_AI4MARS_A_Dataset_for_Terrain-Aware_Autonomous_Driving_on_Mars_CVPRW_2021_paper.pdf"
)
ZOONIVERSE_PROJECT_URL = "https://www.zooniverse.org/projects/hiro-ono/ai4mars"

#: The two archives published on Zenodo (record 15995036, version 0.6).
ZENODO_FILES: Dict[str, Dict[str, object]] = {
    "merged": {
        "name": "ai4mars-dataset-merged-0.6.zip",
        "url": (
            "https://zenodo.org/records/15995036/files/"
            "ai4mars-dataset-merged-0.6.zip?download=1"
        ),
        # Content URL supports HTTP Range requests -> enables partial download.
        "content_url": (
            "https://zenodo.org/api/records/15995036/files/"
            "ai4mars-dataset-merged-0.6.zip/content"
        ),
        "size_bytes": 16_232_481_989,
        "md5": "daf80a86021253292e6c425f97baa5c6",
        "description": (
            "Full merged dataset: EDR images, merged crowd-sourced training "
            "labels, expert 'gold' test labels, rover masks and 30 m range masks."
        ),
    },
    "unmerged": {
        "name": "ai4mars-labels-unmerged.zip",
        "url": (
            "https://zenodo.org/records/15995036/files/"
            "ai4mars-labels-unmerged.zip?download=1"
        ),
        "content_url": (
            "https://zenodo.org/api/records/15995036/files/"
            "ai4mars-labels-unmerged.zip/content"
        ),
        "size_bytes": 1_565_964_853,
        "md5": "49fc7a969dfddc0c06d0020edda432c2",
        "description": (
            "The individual (un-merged) labels produced by each of the ~10 "
            "crowd workers. Uncleaned - useful only for studying label noise."
        ),
    },
}

#: Lighter-weight mirror (parquet) hosted on the Hugging Face Hub.
HUGGINGFACE_REPO = "hassanjbara/AI4MARS"
HUGGINGFACE_URL = f"https://huggingface.co/datasets/{HUGGINGFACE_REPO}"
KAGGLE_URL = "https://www.kaggle.com/datasets/yash92328/ai4mars-terrainaware-autonomous-driving-on-mars"

#: Verified directory tree of `ai4mars-dataset-merged-0.6.zip`.
#: This was read directly from the ZIP central directory over HTTP range
#: requests (146,179 entries, ~30 MB transferred instead of 16.2 GB).
#: Keys are paths relative to the archive root; values are file counts
#: (directories excluded).
ZENODO_V06_TREE: Dict[str, int] = {
    "info.md": 1,
    "changelog.md": 1,
    "TODO.md": 1,
    "label_keys.json": 1,
    # -- Curiosity (MSL), navigation camera (greyscale) --------------------
    "msl/NOTE.txt": 1,
    "msl/ncam/images/edr": 18_127,
    "msl/ncam/images/mxy": 18_097,
    "msl/ncam/images/rng-30m": 18_096,
    "msl/ncam/labels/train": 16_064,
    "msl/ncam/labels/test/masked-gold-min1-100agree": 322,
    "msl/ncam/labels/test/masked-gold-min2-100agree": 322,
    "msl/ncam/labels/test/masked-gold-min3-100agree": 322,
    # -- Curiosity (MSL), mast camera (colour) ----------------------------
    "msl/mcam/images": 9_099,
    "msl/mcam/labels/train": 9_099,
    # -- Spirit + Opportunity (MER) ----------------------------------------
    "mer/NOTE.txt": 1,
    "mer/images/eff": 16_300,
    "mer/images/test": 204,
    "mer/labels/train/merged-unmasked": 8_507,
    "mer/labels/test/masked-gold-min1-100agree": 204,
    "mer/labels/test/masked-gold-min2-100agree": 204,
    "mer/labels/test/masked-gold-min3-100agree": 205,
    "mer/labels/test/raw_unmerged": 559,
    # -- Perseverance (M2020) ----------------------------------------------
    "m2020/images/DATA_NOTES.txt": 1,
    "m2020/images/HAFIQ": 2_122,
    "m2020/images/mcam": 11_369,
    "m2020/images/ncam": 4_573,
    "m2020/labels/NAV": 3_827,
    "m2020/labels/M2020_GEO/mcam": 6_355,
    "m2020/labels/M2020_GEO/ncam": 2_153,
    "m2020/labels/NAV_DATA_NOTE.txt": 1,
}

#: Documentation files that live *inside* the official archive.  They are
#: extracted automatically by ``download_dataset.py --source zenodo-sample``
#: so that the project always ships with the NASA documentation.
ZENODO_DOC_FILES: Tuple[str, ...] = (
    "ai4mars-dataset-merged-0.6/info.md",
    "ai4mars-dataset-merged-0.6/changelog.md",
    "ai4mars-dataset-merged-0.6/TODO.md",
    "ai4mars-dataset-merged-0.6/label_keys.json",
    "ai4mars-dataset-merged-0.6/msl/NOTE.txt",
    "ai4mars-dataset-merged-0.6/mer/NOTE.txt",
    "ai4mars-dataset-merged-0.6/m2020/images/DATA_NOTES.txt",
    "ai4mars-dataset-merged-0.6/m2020/labels/NAV_DATA_NOTE.txt",
)

#: Total number of entries in the official archive (measured).
ZENODO_V06_ENTRY_COUNT: int = 146_179


# ---------------------------------------------------------------------------
# 2. Terrain classes
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TerrainClass:
    """A single semantic terrain class of the AI4Mars label encoding."""

    class_id: int          # value stored in the label PNG (0..3)
    name: str              # human readable name
    short: str             # compact name used in plots / Streamlit legend
    hex_color: str         # hex colour used for visualisation (NOT the file value)
    description: str       # what this terrain physically is on Mars
    traversability: str    # rough hint for rover planners


TERRAIN_CLASSES: List[TerrainClass] = [
    TerrainClass(
        class_id=0,
        name="Soil",
        short="soil",
        hex_color="#D9A441",
        description=(
            "Loose regolith: fine dust, sand and pulverised rock particles "
            "covering the surface. It fills low-lying areas and accumulates "
            "around obstacles."
        ),
        traversability=(
            "Usually traversable, but deep, loose soil can cause wheel slip "
            "and sinkage on slopes."
        ),
    ),
    TerrainClass(
        class_id=1,
        name="Bedrock",
        short="bedrock",
        hex_color="#8C6D46",
        description=(
            "Consolidated, exposed rock - an outcrop, a flat slab or a cliff "
            "face that forms a stable geological substrate."
        ),
        traversability=(
            "Generally the safest terrain when flat; vertical faces and "
            "stepped ledges are hazardous obstacles."
        ),
    ),
    TerrainClass(
        class_id=2,
        name="Sand",
        short="sand",
        hex_color="#E7C87A",
        description=(
            "Accumulated, loose sand - typically rippled dunes and drifts. "
            "Common in crater floors and the lee side of obstacles."
        ),
        traversability=(
            "Risk of wheel slip and sinkage; deep ripples are especially "
            "difficult for wheels to climb."
        ),
    ),
    TerrainClass(
        class_id=3,
        name="Big Rock",
        short="big_rock",
        hex_color="#C1443A",
        description=(
            "Large boulders or embedded rock outcrops that are big enough to "
            "be an obstacle for the rover (roughly > 0.5 m). Note that the "
            "dataset rarely contains 'big rock only' images - big rock is "
            "usually annotated together with sand."
        ),
        traversability=(
            "Potential hazard: can damage wheels, block the path or trap the "
            "rover."
        ),
    ),
]

#: The "no label" sentinel.  Pixels with this value are *ignored* by the loss.
IGNORE_INDEX: int = 255

#: Number of *real* classes the network must predict (NULL is not a class).
NUM_CLASSES: int = len(TERRAIN_CLASSES)

#: Pixel values that legitimately appear in an AI4Mars label PNG.
VALID_LABEL_VALUES: Tuple[int, ...] = tuple(c.class_id for c in TERRAIN_CLASSES) + (IGNORE_INDEX,)

#: Lookup table (256 entries) mapping a raw label pixel value -> class index.
#: This is the exact operation required to turn a label PNG into a training
#: target tensor for `sparse_categorical_crossentropy`.
LABEL_VALUE_TO_CLASS_ID: Dict[int, int] = {c.class_id: c.class_id for c in TERRAIN_CLASSES}
LABEL_VALUE_TO_CLASS_ID[IGNORE_INDEX] = IGNORE_INDEX  # stays 255 -> ignored by loss

#: Friendly lookup used by the visualisations and the Streamlit legend.
CLASS_ID_TO_NAME: Dict[int, str] = {c.class_id: c.name for c in TERRAIN_CLASSES}
CLASS_ID_TO_SHORT: Dict[int, str] = {c.class_id: c.short for c in TERRAIN_CLASSES}
CLASS_ID_TO_HEX: Dict[int, str] = {c.class_id: c.hex_color for c in TERRAIN_CLASSES}

#: The RGB value that each class has inside the *label PNG* (greyscale).
#: NOTE: this is different from `CLASS_ID_TO_HEX`, which is for display only.
LABEL_PNG_RGB: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (1, 1, 1),
    2: (2, 2, 2),
    3: (3, 3, 3),
    IGNORE_INDEX: (255, 255, 255),
}

#: The RGB value that each class has inside the *merged test labels*.
#: The NASA "gold" test labels use full 0-255 greys with 255 = NULL.
TEST_LABEL_PNG_RGB: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (1, 1, 1),
    2: (2, 2, 2),
    3: (3, 3, 3),
    IGNORE_INDEX: (255, 255, 255),
}

#: How the mask files are named in the official (merged) release.
#:   image : <prefix>EDR<suffix>.JPG
#:   label : <prefix>_merged.png
#:   rover : <prefix>MXY<suffix>.png
#:   range : <prefix>RNG<suffix>.png
IMAGE_TOKEN = "EDR"
ROVER_TOKEN = "MXY"
RANGE_TOKEN = "RNG"


#: The official label key, transcribed from `label_keys.json` inside the
#: NASA archive (dataset/raw/nasa_docs/.../label_keys.json).
OFFICIAL_NAV_LABEL_KEY: Dict[int, str] = {
    0: "soil",
    1: "bedrock",
    2: "sand",
    3: "big rock",
    255: "NULL",
}

#: The M2020 "GEO" (geology) taxonomy is a *different, finer* label set.
#: It is documented as beta and is **not** used by this project, but it is
#: listed here so that nobody accidentally mixes the two label spaces.
OFFICIAL_M2020_GEO_LABEL_KEY: Dict[int, str] = {
    0: "bedrock_massive",
    1: "bedrock_layered (angled)",
    2: "bedrock_layered (flat)",
    3: "bedrock_layered (unsure)",
    4: "bedrock_conglomerate",
    5: "bedrock_holey",
    6: "bedrock_unsure",
    10: "float rock(s)_massive",
    11: "float rock(s)_layered (angled)",
    12: "float rock(s)_layered (flat)",
    13: "float rock(s)_layered (unsure)",
    14: "float rock(s)_conglomerate",
    15: "float rock(s)_holey",
    16: "float rock(s)_mixed",
    17: "float rock(s)_unsure",
    20: "sand_dune",
    21: "sand_ripples",
    22: "sand_sand",
    30: "pebbles",
    40: "vein (rare)",
    50: "hill/peak",
    255: "NULL",
}

#: How the labels were produced (verbatim facts from `info.md`).
LABEL_POLICY: Dict[str, str] = {
    "train": (
        "Cleaned + merged crowd-sourced labels: a pixel keeps its class only "
        "if at least 3 labelers annotated it AND at least 2/3 of them agree; "
        "otherwise the pixel is set to NULL (255). Distances beyond 30 m and "
        "the rover itself are masked out."
    ),
    "test": (
        "Merged expert labels drawn by NASA rover planners/scientists, 100% "
        "agreement required per pixel. Three merge levels are published: "
        "min1 (loosest coverage), min2, min3 (strictest / sparsest coverage)."
    ),
}

#: Auxiliary mask product tokens (from `info.md`).
MASK_PRODUCTS: Dict[str, str] = {
    "MXY": "MSL rover mask (binary: 1 = rover visible)",
    "MRL": "MER rover mask (binary: 1 = rover visible)",
    "RNG-30M": "MSL 30 m range mask (binary: 1 = farther than 30 m)",
    "RNL-30M": "MER 30 m range mask (binary: 1 = farther than 30 m)",
}

#: Mission acronyms used by NASA in the archive tree.
MISSIONS: Dict[str, str] = {
    "msl": "Mars Science Laboratory - Curiosity rover",
    "mer": "Mars Exploration Rovers - Spirit and Opportunity rovers "
           "(file name prefix 1 = Opportunity, 2 = Spirit)",
    "m2020": "Mars 2020 - Perseverance rover",
}

#: NASA's own data-quality ranking (from `changelog.md`).
DATA_QUALITY_RANKING: List[str] = [
    "MSL NavCam",
    "MER",
    "MSL MastCam",
    "M2020 NAV",
    "M2020 Geology",
]

#: Image resolution used by the released AI4Mars images (pixels).
TYPICAL_IMAGE_SIZE: Tuple[int, int] = (1024, 1024)


# ---------------------------------------------------------------------------
# 3. Reproducible directory layout
# ---------------------------------------------------------------------------
def project_root() -> Path:
    """Absolute path of the repository root (the parent of `src/`)."""
    return Path(__file__).resolve().parent.parent


@dataclass
class Paths:
    """All directories used by the project, resolved once."""

    root: Path = field(default_factory=project_root)

    @property
    def dataset(self) -> Path:
        return self.root / "dataset"

    @property
    def raw(self) -> Path:
        """Where downloaded archives / extracted official data live (git-ignored)."""
        return self.dataset / "raw"

    @property
    def interim(self) -> Path:
        return self.dataset / "interim"

    @property
    def processed(self) -> Path:
        """Final train/val/test split (git-ignored, regenerated by scripts)."""
        return self.dataset / "processed"

    @property
    def sample_subset(self) -> Path:
        """Small materialised sample used for smoke-tests and the demo app."""
        return self.dataset / "sample_subset"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def figures(self) -> Path:
        return self.outputs / "figures"

    @property
    def reports(self) -> Path:
        return self.outputs / "reports"

    @property
    def logs(self) -> Path:
        return self.outputs / "logs"

    @property
    def models(self) -> Path:
        """Where the checkpoints live.

        The environment variable ``MARS_MODELS_DIR`` overrides the default.
        It exists so that the application and the tests can point at a
        *different* models folder without touching the real checkpoints -
        which is what the headless application test needs when it checks
        the behaviour without a trained model.
        """
        override = os.environ.get("MARS_MODELS_DIR")
        if override:
            return Path(override)
        return self.root / "models"

    def ensure(self) -> "Paths":
        """Create every output directory if it does not exist yet."""
        for p in (self.raw, self.interim, self.processed, self.sample_subset,
                  self.outputs, self.figures, self.reports, self.logs, self.models):
            p.mkdir(parents=True, exist_ok=True)
        return self


PATHS = Paths()


# ---------------------------------------------------------------------------
# 4. Small helpers
# ---------------------------------------------------------------------------
def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert '#RRGGBB' to an (R, G, B) tuple of ints."""
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def class_name(class_id: int) -> str:
    """Human readable name for a class id ('ignore' for the NULL class)."""
    if class_id == IGNORE_INDEX:
        return "NULL (no label)"
    return CLASS_ID_TO_NAME.get(int(class_id), f"unknown-{class_id}")


def describe_classes() -> str:
    """A printable table of the terrain taxonomy (used in notebooks/README)."""
    rows = [f"{'ID':>4}  {'Class':<10} {'Colour':<9} Description",
            "-" * 100]
    for c in TERRAIN_CLASSES:
        rows.append(f"{c.class_id:>4}  {c.name:<10} {c.hex_color:<9} {c.description}")
    rows.append(f"{IGNORE_INDEX:>4}  {'NULL':<10} {'-':<9} "
                "Pixel carries no annotation - ignored by the loss function.")
    return "\n".join(rows)


def default_env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean flag from the environment ('1', 'true', 'yes')."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":  # pragma: no cover - manual inspection helper
    print("NASA AI4Mars - terrain taxonomy")
    print("=" * 100)
    print(describe_classes())
    print()
    print(f"Official landing page : {NASA_OPEN_DATA_URL}")
    print(f"Download (Zenodo)     : {ZENODO_RECORD_URL}")
    print(f"Paper (CVPRW 2021)    : {CVPRW_PAPER_URL}")
    print(f"Project root          : {project_root()}")
