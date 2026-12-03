"""
tests/test_phase1.py
====================
Fast sanity tests for the Phase-1 modules.

They need no network access and no dataset - they test the *logic*:

* the terrain taxonomy and the label encoding are self-consistent,
* the group key really keeps consecutive rover frames together,
* the mask colouring helpers behave,
* the archive index that ships with the project matches the real NASA tree.

Run with::

    python -m pytest tests -q
    python tests/test_phase1.py          # no pytest needed
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset_config import (  # noqa: E402
    CLASS_ID_TO_NAME,
    IGNORE_INDEX,
    NUM_CLASSES,
    OFFICIAL_NAV_LABEL_KEY,
    TERRAIN_CLASSES,
    VALID_LABEL_VALUES,
    ZENODO_V06_ENTRY_COUNT,
)
from dataset_index import derive_group_key, strip_merge_suffix  # noqa: E402
from visualize import mask_to_color, overlay_mask  # noqa: E402


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------
def test_class_ids_are_contiguous() -> None:
    ids = [c.class_id for c in TERRAIN_CLASSES]
    assert ids == list(range(NUM_CLASSES)), ids


def test_official_key_matches_project_taxonomy() -> None:
    """Our class ids must equal NASA's own published NAV label keys."""
    for c in TERRAIN_CLASSES:
        assert OFFICIAL_NAV_LABEL_KEY[c.class_id] == c.name.lower(), (
            f"class {c.class_id}: project says '{c.name.lower()}', "
            f"NASA says '{OFFICIAL_NAV_LABEL_KEY[c.class_id]}'"
        )
    assert OFFICIAL_NAV_LABEL_KEY[IGNORE_INDEX] == "NULL"


def test_valid_label_values() -> None:
    assert set(VALID_LABEL_VALUES) == {0, 1, 2, 3, 255}
    assert len(CLASS_ID_TO_NAME) == NUM_CLASSES


def test_display_colours_are_distinct() -> None:
    colours = [c.hex_color for c in TERRAIN_CLASSES]
    assert len(set(colours)) == len(colours), colours


# ---------------------------------------------------------------------------
# Grouping / leakage protection
# ---------------------------------------------------------------------------
def test_consecutive_frames_share_a_group() -> None:
    """Two frames taken seconds apart must land in the SAME group."""
    a = derive_group_key("NLA_397586928EDR_F0010008AUT_04096M1.JPG")
    b = derive_group_key("NLA_397586934EDR_F0010008AUT_04096M1.JPG")
    assert a == b, (a, b)


def test_different_drives_get_different_groups() -> None:
    a = derive_group_key("NLA_397586928EDR_F0010008AUT_04096M1.JPG")
    b = derive_group_key("NLA_397681339EDR_F0020000AUT_04096M1.JPG")
    assert a != b, (a, b)


def test_group_key_works_for_every_mission() -> None:
    names = [
        "NLA_397586928EDR_F0010008AUT_04096M1.JPG",          # MSL NavCam
        "1150ML0052000010501746E01_XXXX.JPG",                 # MSL MastCam
        "1n128367857eff0200p1512l0m1.JPG",                    # MER
        "ZL0_0011_0667930092_064EBY_N0030000ZCAM00015_0340LUJ.jpg",  # M2020 MastCam
        "VgncRawLeft_0684693433-41490_rectified.jpeg",       # M2020 NavCam
    ]
    for name in names:
        key = derive_group_key(name)
        assert key and key.isdigit(), (name, key)


# ---------------------------------------------------------------------------
# Label-name handling
# ---------------------------------------------------------------------------
def test_strip_merge_suffix() -> None:
    assert strip_merge_suffix("NLA_409036068EDR_F0051606NCAM00348M1_merged") == \
        "NLA_409036068EDR_F0051606NCAM00348M1"
    assert strip_merge_suffix("1n128367857eff0200p1512l0m1_merged6") == \
        "1n128367857eff0200p1512l0m1"
    assert strip_merge_suffix("ZL0_0011_0667930092_x_merged9") == \
        "ZL0_0011_0667930092_x"


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------
def test_mask_to_color_shape_and_values() -> None:
    mask = np.array([[0, 1], [2, 255]], dtype=np.uint8)
    rgb = mask_to_color(mask)
    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.uint8
    assert tuple(rgb[0, 0]) == (217, 164, 65)      # soil #D9A441
    assert tuple(rgb[0, 1]) == (140, 109, 70)      # bedrock #8C6D46
    assert tuple(rgb[1, 0]) == (231, 200, 122)      # sand #E7C87A
    assert tuple(rgb[1, 1]) == (43, 43, 43)        # NULL #2B2B2B


def test_overlay_leaves_null_pixels_untouched() -> None:
    image = np.full((4, 4, 3), 10, dtype=np.uint8)
    mask = np.full((4, 4), IGNORE_INDEX, dtype=np.uint8)
    mask[0, 0] = 0
    out = overlay_mask(image, mask, alpha=1.0)
    assert tuple(out[0, 0]) == (217, 164, 65)      # soil painted
    assert tuple(out[3, 3]) == (10, 10, 10)        # NULL untouched


# ---------------------------------------------------------------------------
# The verified archive index that ships with the project
# ---------------------------------------------------------------------------
def test_archive_index_matches_nasa_tree() -> None:
    index_path = ROOT / "outputs" / "reports" / "ai4mars_archive_index_v0.6.json"
    if not index_path.exists():
        print("  (skipped - archive index not generated yet)")
        return
    import json

    entries = json.loads(index_path.read_text(encoding="utf-8"))
    assert len(entries) == ZENODO_V06_ENTRY_COUNT, len(entries)

    folders = {}
    for entry in entries:
        parts = Path(entry["name"]).parts
        if len(parts) > 2:
            key = "/".join(parts[1:-1])
            folders[key] = folders.get(key, 0) + 1

    assert folders["msl/ncam/images/edr"] == 18_127
    assert folders["msl/ncam/labels/train"] == 16_064
    assert folders["msl/ncam/labels/test/masked-gold-min1-100agree"] == 322
    assert folders["msl/mcam/images"] == 9_099
    assert folders["mer/images/eff"] == 16_300
    assert folders["m2020/labels/NAV"] == 3_827
    assert folders["m2020/labels/M2020_GEO/mcam"] == 6_355


# ---------------------------------------------------------------------------
# Minimal runner so the file works without pytest
# ---------------------------------------------------------------------------
def _run_all() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {test.__name__}: {exc}")
        except Exception as exc:  # pragma: no cover
            failed += 1
            print(f"  ERROR {test.__name__}: {type(exc).__name__}: {exc}")
    print()
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
