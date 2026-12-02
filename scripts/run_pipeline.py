"""Run the complete, reproducible pipeline:
dataset -> training & evaluation -> example validation & speed-up -> optimisation.

Usage:
    python scripts/run_pipeline.py --config configs/default.yaml  # from scratch (new data)
    python scripts/run_pipeline.py --skip-dataset          # thesis data (configs/thesis.yaml)
    python scripts/run_pipeline.py --config configs/quick.yaml   # smoke test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import generate_dataset  # noqa: E402
import optimize_laminate  # noqa: E402
import train_and_evaluate  # noqa: E402
import validate_examples  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-dataset", action="store_true")
    ap.add_argument("--skip-training", action="store_true")
    args = ap.parse_args()
    base = ["--config", args.config] if args.config else []
    t0 = time.perf_counter()
    stages = []
    if not args.skip_dataset:
        stages.append(("dataset", generate_dataset.main))
    if not args.skip_training:
        stages.append(("training & evaluation", train_and_evaluate.main))
    stages += [("examples & speed-up", validate_examples.main),
               ("optimisation", optimize_laminate.main)]
    for name, fn in stages:
        print(f"\n{'=' * 70}\nSTAGE: {name}\n{'=' * 70}")
        fn(base)
    print(f"\nPipeline finished in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
