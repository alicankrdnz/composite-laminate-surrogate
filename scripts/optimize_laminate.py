"""Stage 4 - surrogate-driven multi-objective laminate optimisation (NSGA-II)
with CLT verification of every Pareto design.

Usage:
    python scripts/optimize_laminate.py [--config ...] [--set optimization.load=[1000,0,200]]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from laminate_surrogate import visualization as viz  # noqa: E402
from laminate_surrogate.config import load_config, resolve  # noqa: E402
from laminate_surrogate.materials import get_material  # noqa: E402
from laminate_surrogate.optimization import (NSGA2, DesignProblem, NSGA2Config,  # noqa: E402
                                             clt_evaluator, surrogate_evaluator,
                                             verify_designs)
from laminate_surrogate.training import Surrogate  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    oc = cfg["optimization"]
    res_dir = resolve(cfg["paths"]["results"]) / "optimization"
    fig_dir = resolve(cfg["paths"]["results"]) / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)

    arch = oc["surrogate"]
    if arch == "best":  # chosen by train_and_evaluate.py on the test set
        arch = (resolve(cfg["paths"]["results"]) / "best_model.txt").read_text().strip()
    oc["surrogate"] = arch
    sur = Surrogate.load(resolve(cfg["paths"]["models"]) / f"{arch}.pt")
    problem = DesignProblem(
        material=get_material(oc["material"]), N=oc["load"],
        allowed_angles=oc["allowed_angles"], min_plies=oc["min_plies"],
        max_plies=min(oc["max_plies"], sur.pre.max_plies), max_thickness=oc["max_thickness"],
        max_displacement=oc["max_displacement"], min_safety_factor=oc["min_safety_factor"],
        stiffness_metric=oc["stiffness_metric"], surrogate_margin=oc["surrogate_margin"],
        balanced=oc.get("balanced", False),
        training_stress_range=tuple(cfg["dataset"]["stress_range"]))
    ncfg = NSGA2Config(pop_size=oc["pop_size"], generations=oc["generations"], seed=cfg["seed"])

    print(f"NSGA-II with the '{oc['surrogate']}' surrogate | {oc['material']} | N = {oc['load']}")
    res = NSGA2(problem, surrogate_evaluator(sur), ncfg).run()
    mask = res.pareto_mask()
    print(f"  {res.n_evaluations} surrogate evaluations in {res.runtime_s:.1f} s, "
          f"{mask.sum()} feasible Pareto designs")
    if not mask.any():
        print("  no surrogate-feasible design found: relax the constraints or run more "
              "generations; optimisation outputs not written")
        (res_dir / "optimization_summary.json").write_text(json.dumps(
            {"n_evaluations": res.n_evaluations, "runtime_s": res.runtime_s, "n_pareto": 0},
            indent=1))
        return
    pareto = res.to_frame(mask).sort_values("weight").reset_index(drop=True)
    pareto.to_csv(res_dir / "pareto_surrogate.csv", index=False)

    ver = verify_designs(problem, res, mask)
    ver.to_csv(res_dir / "pareto_verified_clt.csv", index=False)
    n_ok = int(ver["feasible_clt"].sum())
    print(f"  CLT verification: {n_ok}/{len(ver)} Pareto designs satisfy all constraints")
    err_cols = [c for c in ver.columns if c.endswith("_rel_err")]
    err = ver[err_cols].abs().describe().loc[["mean", "50%", "max"]] * 100
    print("  |surrogate - CLT| / CLT [%] over Pareto designs:")
    print(err.round(2).to_string())
    summary = {"n_evaluations": res.n_evaluations, "runtime_s": res.runtime_s,
               "n_pareto": int(mask.sum()), "n_feasible_after_clt": n_ok,
               "mean_abs_rel_err_pct": err.loc["mean"].to_dict()}

    # ---------------------------------------------- figures (surrogate vs CLT)
    viz.plot_pareto(pareto, "weight", "stiffness", c="failure_load",
                    xlabel="areal mass [kg/m²]", ylabel=f"{oc['stiffness_metric']} [N/mm]",
                    clabel="FPF load [N/mm] (surrogate)",
                    title="Weight vs stiffness trade-off (Pareto set)",
                    verified=ver, vx="weight_kg_m2", vy="stiffness_clt",
                    path=fig_dir / "pareto_weight_vs_stiffness.png")
    viz.plot_pareto(pareto, "weight", "failure_load", c="failure_index",
                    xlabel="areal mass [kg/m²]", ylabel="first-ply failure load [N/mm]",
                    clabel="max failure index (surrogate)",
                    title="Pareto front: weight vs first-ply failure load",
                    verified=ver, vx="weight_kg_m2", vy="failure_load_clt",
                    path=fig_dir / "pareto_weight_vs_failure_load.png")

    # ---------------------------- optional: same optimisation driven by CLT
    if oc.get("compare_with_clt_driven", False):
        print("\nReference run: NSGA-II driven directly by the CLT solver")
        res_c = NSGA2(problem, clt_evaluator(), ncfg).run()
        mc = res_c.pareto_mask()
        pc = res_c.to_frame(mc).sort_values("weight").reset_index(drop=True)
        pc.to_csv(res_dir / "pareto_clt_driven.csv", index=False)
        print(f"  {res_c.n_evaluations} CLT evaluations in {res_c.runtime_s:.1f} s, "
              f"{mc.sum()} Pareto designs")
        summary.update({"clt_driven_runtime_s": res_c.runtime_s,
                        "clt_driven_n_pareto": int(mc.sum()),
                        "optimizer_speedup": res_c.runtime_s / res.runtime_s})
        # lightest feasible design of each run (CLT-verified for the surrogate run)
        feas = ver[ver["feasible_clt"]]
        if len(feas):
            summary["lightest_feasible_surrogate_run_kg_m2"] = float(feas["weight_kg_m2"].min())
        summary["lightest_feasible_clt_run_kg_m2"] = float(pc["weight"].min()) if len(pc) else None
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.scatter(pc["weight"], pc["failure_load"], s=30, facecolor="none", edgecolor="k",
                   label="Pareto set, CLT-driven NSGA-II")
        ax.scatter(ver["weight_kg_m2"], ver["failure_load_clt"], s=18, color="#d62728",
                   marker="x", label="Pareto set, surrogate-driven (CLT-verified)")
        ax.set_xlabel("areal mass [kg/m²]")
        ax.set_ylabel("first-ply failure load [N/mm] (CLT)")
        ax.set_title(f"Surrogate-driven vs CLT-driven optimisation "
                     f"({res.runtime_s:.1f} s vs {res_c.runtime_s:.1f} s)", fontsize=9)
        ax.legend(fontsize=7)
        fig.savefig(fig_dir / "pareto_surrogate_vs_clt_driven.png", bbox_inches="tight")
        plt.close(fig)

    with open(res_dir / "optimization_summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\nLightest CLT-verified feasible designs:")
        print(ver[ver["feasible_clt"]].head(8)[
            ["stacking", "weight_kg_m2", "stiffness_clt", "failure_load_clt",
             "safety_factor_surrogate", "safety_factor_clt", "displacement_clt"]]
              .round(3).to_string())


if __name__ == "__main__":
    main()
