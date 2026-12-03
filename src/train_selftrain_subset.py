"""
train_selftrain_subset.py
=========================

Self-training on a representative subset of the 6 737 pseudo-labeled images.
Much faster than training on all images while still benefiting from the
diverse new data.

Usage
-----
    python src/train_selftrain_subset.py --epochs 10 --limit-train 1500 --limit-val 200
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_selftrain import build_manifest, assign_splits, write_manifest


def main() -> int:
    # Build manifest
    records, total = build_manifest()
    if total == 0:
        raise SystemExit("No pseudo-labeled images found.")

    # Assign splits
    assign_splits(records, seed=42)

    # Write manifest
    write_manifest(records)

    print()
    print("=" * 70)
    print("Manifest ready. Now run training with:")
    print()
    print("  python src/train_selftrain.py \\")
    print("    --epochs 10 --limit-train 1500 --limit-val 200 \\")
    print("    --learning-rate 5e-4 --early-stopping 5 --seed 42")
    print()
    print("Or just run the full pipeline with limits:")
    print("  python -c \"from train_selftrain_subset import *; import sys; sys.argv=['x','--epochs','10','--limit-train','1500','--limit-val','200']; from train_selftrain import main; main()\"")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
