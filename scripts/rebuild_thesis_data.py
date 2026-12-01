"""Relabel the adaptively augmented dataset and the stress test with the
thesis-level physics (nominal inputs, hidden specimen variability, cure
residual stresses, Hashin, progressive failure, plate buckling).

The nominal designs and loads (and therefore the leakage-free splits) are
kept; only ground truth and nominal input columns are recomputed. Rows whose
specimen is cracked by the cure residual stresses alone are dropped and the
splits are remapped.

Usage:
    python scripts/rebuild_thesis_data.py [--config configs/thesis.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from laminate_surrogate.config import load_config, resolve  # noqa: E402
from laminate_surrogate.dataset import (default_settings, relabel_dataset,  # noqa: E402
                                        validate_dataset)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(resolve("configs/thesis.yaml")))
    ap.add_argument("--source", default="data/laminate_dataset_v3.csv.gz")
    ap.add_argument("--source-splits", default="data/splits_v3.json")
    ap.add_argument("--source-stress", default="data/stress_test_v3.csv.gz")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    d = cfg["dataset"]
    settings = default_settings(criterion=d["criterion"], thermal=d.get("thermal", True),
                                buckling_panel=d.get("buckling_panel"),
                                uncertainty=d.get("uncertainty", True),
                                tolerances=d.get("tolerances"))
    print("settings:", json.dumps(settings), flush=True)
    seed = cfg["seed"]

    t0 = time.perf_counter()
    src = pd.read_csv(resolve(args.source))
    new = relabel_dataset(src, settings, seed, d["max_plies"])
    with open(resolve(args.source_splits)) as f:
        split = json.load(f)
    old_to_new = -np.ones(len(src), int)
    old_to_new[new["orig_index"].to_numpy()] = np.arange(len(new))
    new_split = {k: [int(old_to_new[i]) for i in v if old_to_new[i] >= 0]
                 for k, v in split.items()}
    new = new.drop(columns=["orig_index"])
    checks = validate_dataset(new)
    print(f"dataset: {len(src)} -> {len(new)} rows in {time.perf_counter() - t0:.0f} s; "
          f"checks: {checks}", flush=True)
    if not all(checks.values()):
        raise SystemExit("validity checks failed")
    groups = {k: set(new["group"].iloc[v]) for k, v in new_split.items()}
    assert not (groups["train"] & groups["test"]) and not (groups["val"] & groups["test"])
    new.to_csv(resolve(cfg["paths"]["dataset"]), index=False, float_format="%.8g")
    with open(resolve(cfg["paths"]["splits"]), "w") as f:
        json.dump(new_split, f)
    print("splits:", {k: len(v) for k, v in new_split.items()}, flush=True)

    t0 = time.perf_counter()
    st = relabel_dataset(pd.read_csv(resolve(args.source_stress)), settings, seed,
                         d["max_plies"]).drop(columns=["orig_index"])
    st.to_csv(resolve(cfg["paths"]["stress_test"]), index=False, float_format="%.8g")
    print(f"stress test: {len(st)} rows in {time.perf_counter() - t0:.0f} s", flush=True)

    ex = resolve(cfg["paths"]["example_dataset"])
    ex.parent.mkdir(parents=True, exist_ok=True)
    new.sample(500, random_state=0).to_csv(ex, index=False, float_format="%.6g")
    res = resolve(cfg["paths"]["results"])
    res.mkdir(parents=True, exist_ok=True)
    new[["n_plies", "thickness", "Vf", "E1", "E2", "N_mag", "Ex", "fi_max", "safety_factor",
         "structural_sf", "buckling_load_factor", "fpf_load", "lpf_load", "max_displacement",
         "act_angle_dev_rms", "act_B_norm"]].describe().to_csv(res / "dataset_summary.csv")
    for col in ("material", "load_type", "source", "governing_mode", "critical_mode"):
        new[col].value_counts().to_csv(res / f"dataset_{col}.csv")


if __name__ == "__main__":
    main()
