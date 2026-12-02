"""Stage 1 - generate the synthetic CLT dataset and the leakage-free split.

Usage:
    python scripts/generate_dataset.py --config configs/default.yaml [--set dataset.n_configs=20000]
    python scripts/generate_dataset.py --expand 5000      # append 5000 new configurations
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from laminate_surrogate.config import load_config, resolve  # noqa: E402
from laminate_surrogate.dataset import generate_dataset, validate_dataset  # noqa: E402
from laminate_surrogate.preprocessing import group_split  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. dataset.n_configs=2000")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing dataset (refused otherwise)")
    ap.add_argument("--expand", type=int, default=0,
                    help="append this many new configurations to the existing dataset")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    d = dict(cfg["dataset"])
    fractions = d.pop("split_fractions")
    out = resolve(cfg["paths"]["dataset"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not (args.expand or args.overwrite):
        raise SystemExit(f"{out} exists; pass --overwrite to replace it (the thesis data is "
                         f"built by rebuild_thesis_data.py + adaptive_sampling.py, see README)")

    if args.expand:
        old = pd.read_csv(out)
        start = int(old["config_id"].max()) + 1
        d["n_configs"] = args.expand
        new = generate_dataset(seed=cfg["seed"], start_id=start, **d)
        df = pd.concat([old, new], ignore_index=True)
    else:
        df = generate_dataset(seed=cfg["seed"], **d)

    checks = validate_dataset(df)
    print("Physical validity checks:", json.dumps(checks, indent=1))
    if not all(checks.values()):
        raise SystemExit("Dataset failed validity checks")
    df.to_csv(out, index=False, float_format="%.8g")
    print(f"Saved {len(df)} rows x {df.shape[1]} columns -> {out}")

    split = group_split(df, fractions, seed=cfg["seed"])
    groups = {k: set(df["group"].iloc[v]) for k, v in split.items()}
    assert not (groups["train"] & groups["val"]) and not (groups["train"] & groups["test"]) \
        and not (groups["val"] & groups["test"]), "group leakage between splits"
    with open(resolve(cfg["paths"]["splits"]), "w") as f:
        json.dump({k: v.tolist() for k, v in split.items()}, f)
    print("Split (rows / unique stacking sequences): " + ", ".join(
        f"{k}: {len(v)} / {len(groups[k])}" for k, v in split.items()))

    ex = resolve(cfg["paths"]["example_dataset"])
    ex.parent.mkdir(parents=True, exist_ok=True)
    df.sample(min(500, len(df)), random_state=0).to_csv(ex, index=False, float_format="%.6g")
    print(f"Example subset -> {ex}")

    summary = df[["n_plies", "thickness", "Vf", "E1", "E2", "N_mag", "Ex", "fi_max",
                  "safety_factor", "fpf_load", "lpf_load", "max_displacement"]].describe()
    res = resolve(cfg["paths"]["results"])
    res.mkdir(parents=True, exist_ok=True)
    summary.to_csv(res / "dataset_summary.csv")
    df["material"].value_counts().to_csv(res / "dataset_materials.csv")
    df["load_type"].value_counts().to_csv(res / "dataset_load_types.csv")


if __name__ == "__main__":
    main()
