"""Compare the solver (and the surrogate, where its inputs are inside the
training space) with published experiments (data/experimental/benchmarks.json).

* O'Brien (NASA TM-84592): free-edge delamination onset strain of three
  T300/5208 quasi-isotropic laminates (A calibrates the boundary-layer length,
  B and C are validation points).
* Shahid / Sleight et al.: rail-shear final failure of a T300/976 cross-ply.
* Starnes & Rouse panel C4: buckling and post-buckling collapse of a
  compression-loaded T300/5208 plate.

Usage:
    python scripts/validate_experiments.py [--config configs/thesis.yaml]
Outputs: results/experimental_validation.csv, results/figures/experimental_validation.png
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from laminate_surrogate.analysis import analyze_laminate  # noqa: E402
from laminate_surrogate.config import load_config, resolve  # noqa: E402
from laminate_surrogate.laminate import symmetric  # noqa: E402
from laminate_surrogate.materials import Environment, get_material  # noqa: E402

LBF = 4.448222  # N


def material(spec: dict):
    m = get_material(spec["base"])
    return replace(m, **{k: v for k, v in spec.items() if not k.startswith("_") and k != "base"})


def load_surrogate(cfg):
    from laminate_surrogate.training import Surrogate
    path = resolve(cfg["paths"]["models"]) / f"{(resolve(cfg['paths']['results']) / 'best_model.txt').read_text().strip()}.pt"
    try:
        sur = Surrogate.load(path)
    except Exception as exc:  # noqa: BLE001
        print(f"surrogate not available ({exc}); solver only")
        return None
    return sur if "delam_inv" in sur.pre.target_names else None


def surrogate_predict(sur, lam, N, env):
    from laminate_surrogate.training import design_frame
    return sur.predict(design_frame([lam], N, sur.pre.max_plies, env))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    data = json.loads((resolve("data/experimental/benchmarks.json")).read_text(encoding="utf-8"))
    sur = load_surrogate(cfg)
    rows = []

    # --- O'Brien edge delamination
    d = data["obrien_edge_delamination"]
    m = material(d["material"])
    env = Environment(**{k: v for k, v in d["environment"].items() if not k.startswith("_")})
    for lmt in d["laminates"]:
        lam = symmetric(lmt["half"], m)
        N = [100.0, 0.0, 0.0]
        r = analyze_laminate(lam, N, env=env, progressive=False)
        eps_unit = r["eps0"][0]
        pred = r["delamination_load_factor"] * eps_unit
        j = r["delamination_interface"]
        row = {"case": f"O'Brien {lmt['id']} [{'/'.join(str(a) for a in lmt['half'])}]s",
               "quantity": "delamination onset strain", "experiment": lmt["onset_strain"],
               "exp_low": lmt["range"][0], "exp_high": lmt["range"][1], "solver": pred,
               "role": "calibration" if lmt["id"] == "A" else "validation",
               "solver_interface": f"{lam.angles[j - 1]:g}/{lam.angles[j]:g}",
               "exp_interface": lmt["interface"]}
        if sur is not None:
            p = surrogate_predict(sur, lam, N, env)
            row["surrogate"] = float(p["delamination_load_factor"][0]) * eps_unit
        rows.append(row)

    # --- rail shear
    d = data["rail_shear_T300_976"]
    lam = symmetric(d["half"], material(d["material"]))
    env = Environment(**{k: v for k, v in d["environment"].items() if not k.startswith("_")})
    N = [0.0, 0.0, d["final_failure_Nxy"]]
    r = analyze_laminate(lam, N, env=env, buckling_panel=None)
    row = {"case": "Rail shear T300/976 [0_6/90_6]s", "quantity": "final failure Nxy [N/mm]",
           "experiment": d["final_failure_Nxy"], "solver": r["lpf_load"], "role": "validation",
           "solver_fpf": r["fpf_load"], "fe_hashin": d["fe_predictions_lbf"]["Hashin"][1] * LBF / 152.4}
    if sur is not None:
        row["surrogate"] = float(surrogate_predict(sur, lam, N, env)["lpf_load"][0])
    rows.append(row)

    # --- Starnes & Rouse C4: buckling and post-buckling collapse
    d = data["starnes_rouse_C4"]
    lam = symmetric(d["half"], material(d["material"]))
    env = Environment(**{k: v for k, v in d["environment"].items() if not k.startswith("_")})
    r = analyze_laminate(lam, [-1.0, 0.0, 0.0], env=env, buckling_panel=tuple(d["panel_mm"]),
                         progressive=False)
    rows.append({"case": "Starnes-Rouse C4 (compression)", "quantity": "buckling load |Nx| [N/mm]",
                 "experiment": abs(d["buckling_Nx"]), "solver": r["buckling_load"],
                 "role": "validation (exp. read from figure)"})
    rows.append({"case": "Starnes-Rouse C4 (compression)", "quantity": "collapse load |Nx| [N/mm]",
                 "experiment": abs(d["failure_Nx"]), "solver": r["postbuckling_load_factor"],
                 "role": "validation", "solver_fpf": r["safety_factor"],
                 "fe_hashin": d["fe_failure_lbf"]["Hashin"] * LBF / d["panel_mm"][1]})

    df = pd.DataFrame(rows)
    df["solver_err_pct"] = 100 * (df["solver"] / df["experiment"] - 1)
    if "surrogate" in df:
        df["surrogate_err_pct"] = 100 * (df["surrogate"] / df["experiment"] - 1)
    res_dir = resolve(cfg["paths"]["results"])
    df.to_csv(res_dir / "experimental_validation.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 220)
    print(df.drop(columns=[c for c in ("exp_low", "exp_high") if c in df]).round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    lab = [f"{c}\n{q}" for c, q in zip(df["case"], df["quantity"])]
    y = np.arange(len(df))[::-1]
    ax.axvline(0, color="k", lw=0.8)
    ax.barh(y + 0.18, df["solver_err_pct"], 0.34, color="0.45", label="solver (CLT + models)")
    if "surrogate_err_pct" in df:
        ax.barh(y - 0.18, df["surrogate_err_pct"].fillna(0), 0.34, color="#9467bd",
                label="surrogate")
    ax.set_yticks(y, lab, fontsize=7)
    ax.set_xlabel("prediction error vs. experiment [%]")
    ax.set_title("Validation against published experiments", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(res_dir / "figures" / "experimental_validation.png", dpi=150)
    print(f"wrote {res_dir / 'experimental_validation.csv'}")


if __name__ == "__main__":
    main()
