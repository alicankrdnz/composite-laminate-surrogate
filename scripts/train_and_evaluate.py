"""Stage 2 - train the deep-learning surrogates and the classical ML baselines,
then evaluate everything on the held-out test set (unseen stacking sequences).

Usage:
    python scripts/train_and_evaluate.py [--config ...] [--archs mlp cnn] [--no-baselines]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from laminate_surrogate import visualization as viz  # noqa: E402
from laminate_surrogate.config import load_config, resolve  # noqa: E402
from laminate_surrogate.evaluation import (critical_ply_metrics,  # noqa: E402
                                           evaluate_predictions, fit_baselines,
                                           ground_truth_consistency,
                                           physics_consistency_metrics, ply_metrics)
from laminate_surrogate.models import build_model  # noqa: E402
from laminate_surrogate.preprocessing import Preprocessor, target_values  # noqa: E402
from laminate_surrogate.training import (Surrogate, TrainConfig, model_dims,  # noqa: E402
                                         save_surrogate, train_member)

KEY_PLOTS = {  # target -> (label, log axes, symlog)
    "fi_max": ("max failure index (Hashin)", False, True),
    "structural_sf": ("structural safety factor", True, False),
    "fpf_load": ("first-ply failure load [N/mm]", True, False),
    "safety_factor": ("safety factor", True, False),
    "lpf_load": ("last-ply failure load [N/mm]", True, False),
    "A11": ("A11 [N/mm]", True, False),
    "D11": ("D11 [N·mm]", True, False),
    "max_displacement": ("max displacement [mm]", True, False),
    "buckling_inv": ("inverse buckling load 1/N_cr [mm/N]", False, False),
    "delam_inv": ("inverse delamination onset load [mm/N]", False, False),
    "collapse_sf": ("collapse safety factor (post-buckling allowed)", True, False),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--archs", nargs="*", default=None)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training: load saved ensembles from models/ and re-evaluate")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    tc = cfg["training"]
    res_dir = resolve(cfg["paths"]["results"])
    fig_dir = res_dir / "figures"
    model_dir = resolve(cfg["paths"]["models"])
    for d in (res_dir, fig_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not resolve(cfg["paths"]["dataset"]).exists():
        raise SystemExit(f"dataset {cfg['paths']['dataset']} not found - generate it first: "
                         f"python scripts/generate_dataset.py --config {args.config or 'configs/thesis.yaml'}")
    df = pd.read_csv(resolve(cfg["paths"]["dataset"]))
    with open(resolve(cfg["paths"]["splits"])) as f:
        split = {k: np.asarray(v) for k, v in json.load(f).items()}
    d_tr, d_va, d_te = (df.iloc[split[k]].reset_index(drop=True) for k in ("train", "val", "test"))
    print(f"train {len(d_tr)}  val {len(d_va)}  test {len(d_te)} rows")

    archs = args.archs or tc["architectures"]
    if args.eval_only:  # the saved models carry the preprocessor they were trained with
        pre = Preprocessor.from_state_dict(torch.load(
            model_dir / f"{archs[0]}.pt", map_location="cpu", weights_only=True)["preprocessor"])
    else:
        pre = Preprocessor(max_plies=cfg["dataset"]["max_plies"]).fit(d_tr)
    preds, histories, rows, ply_rows, timing = {}, {}, [], [], {}
    sur_objs = {}
    n_ens = int(tc.get("ensemble_size", 1))
    n_par = int(tc.get("parallel_jobs", 1))
    threads = max(1, (os.cpu_count() or 2) // n_par) if n_par > 1 else tc.get("threads", 0)

    def make_cfg(arch, j):
        return TrainConfig(
            arch=arch, epochs=tc["epochs"], batch_size=tc["batch_size"], lr=tc["lr"],
            weight_decay=tc["weight_decay"], ply_loss_weight=tc["ply_loss_weight"],
            crit_loss_weight=tc.get("crit_loss_weight", 0.1),
            crit_weight_beta=tc.get("crit_weight_beta", 4.0),
            crit_weight_tau=tc.get("crit_weight_tau", 0.05),
            patience=tc["patience"], seed=cfg["seed"] + 1000 * j,
            model_kwargs=tc["model_kwargs"].get(arch, {}), threads=threads)

    jobs = [{"cfg": asdict(make_cfg(a, j)), "dataset": str(resolve(cfg["paths"]["dataset"])),
             "splits": str(resolve(cfg["paths"]["splits"])), "max_plies": pre.max_plies}
            for a in archs for j in range(n_ens)]
    print(f"\n=== training {len(jobs)} networks ({len(archs)} architectures x {n_ens} "
          f"ensemble members), {n_par} in parallel x {threads} threads ===", flush=True)
    t_all = time.perf_counter()
    if args.eval_only:
        results = []
        for a in archs:
            ck = torch.load(model_dir / f"{a}.pt", map_location="cpu", weights_only=True)
            with open(model_dir / f"{a}.history.json") as f:
                hs = json.load(f)
            results += [(a, j, sd, h) for j, (sd, h) in enumerate(zip(ck["members"], hs))]
    elif n_par > 1:
        with ProcessPoolExecutor(max_workers=n_par) as ex:
            results = list(ex.map(train_member, jobs))
    else:
        results = [train_member(j) for j in jobs]
    print(f"training finished in {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)

    for arch in archs:
        res_a = sorted([r for r in results if r[0] == arch], key=lambda r: r[1])
        members, hists = [], []
        for _, _, sd, h in res_a:
            m = build_model(arch, model_dims(pre), **tc["model_kwargs"].get(arch, {}))
            m.load_state_dict(sd)
            members.append(m)
            hists.append(h)
        if not args.eval_only:
            save_surrogate(model_dir / f"{arch}.pt", members, make_cfg(arch, 0), pre, hists)
        histories[arch] = hists[0]
        sur_objs[arch] = Surrogate(members, pre, arch)
        for label, sur in ((arch, sur_objs[arch]),
                           (f"{arch} (single)", Surrogate(members[:1], pre, arch))):
            if label.endswith("(single)") and n_ens == 1:
                continue
            sur.predict(d_te.iloc[:256])  # warm-up
            t0 = time.perf_counter()
            p = sur.predict(d_te)
            dt = (time.perf_counter() - t0) / len(d_te)
            m = evaluate_predictions(d_te, p)
            pm = ply_metrics(d_te, p, pre.max_plies)
            pr = critical_ply_metrics(d_te, p["critical_ply_from_R"], pre.max_plies)
            ply_rows.append({"model": label, "n_members": len(sur.models),
                             "n_params": hists[0]["n_params"],
                             "train_time_s": float(np.sum([h["train_time_s"] for h in hists[:len(sur.models)]])),
                             "inference_us_per_sample": 1e6 * dt, **pm,
                             "critical_ply_accuracy_argmin_R": pr["critical_ply_accuracy"]})
            print(f"  [{label}] test: fpf_load R2={m.loc['fpf_load', 'R2']:.4f}  "
                  f"fi_max R2(log)={m.loc['fi_max', 'R2_transformed']:.4f}  "
                  f"critical ply exact={pm['critical_ply_accuracy']:.3f} "
                  f"tol2%={pm['critical_ply_acc_tol2']:.3f} tol5%={pm['critical_ply_acc_tol5']:.3f}",
                  flush=True)
            if label == arch:
                timing[arch] = dt
                preds[arch] = p
                m["model"] = arch
                rows.append(m.reset_index())

    if tc.get("baselines", True) and not args.no_baselines:
        print("\n=== classical ML baselines ===")
        for name, b in fit_baselines(pre, d_tr, seed=cfg["seed"]).items():
            sur_objs[name] = b
            t0 = time.perf_counter()
            p = b.predict(d_te)
            timing[name] = (time.perf_counter() - t0) / len(d_te)
            preds[name] = p
            m = evaluate_predictions(d_te, p)
            m["model"] = name
            rows.append(m.reset_index())
            ply_rows.append({"model": name, "inference_us_per_sample": 1e6 * timing[name]})

    st = cfg["paths"].get("stress_test")
    if st and resolve(st).exists():  # held-out hard cases (coupled / optimiser-found layups)
        from laminate_surrogate.adaptive import stress_metrics
        stress = pd.read_csv(resolve(st))
        srows = [{"model": k, **stress_metrics(stress, s.predict(stress), pre.max_plies)}
                 for k, s in sur_objs.items()]
        sdf = pd.DataFrame(srows)
        sdf.to_csv(res_dir / "stress_test_metrics.csv", index=False)
        print("\nStress test (held-out coupled / optimiser-found layups)")
        print(sdf.round(2).to_string(index=False), flush=True)

    # ---------------------------------------------- physical-consistency table
    pc_rows = [{"model": "ground truth (specimen CLT)",
                **ground_truth_consistency(d_te, pre.max_plies)}]
    for k, sobj in sur_objs.items():
        pc_rows.append({"model": k, **physics_consistency_metrics(d_te, sobj, pre.max_plies,
                                                                  pred=preds.get(k))})
    pc = pd.DataFrame(pc_rows)
    pc.to_csv(res_dir / "physics_consistency_metrics.csv", index=False)
    print("\nPhysical-consistency metrics (test set)")
    print(pc.round(3).to_string(index=False), flush=True)

    metrics = pd.concat(rows, ignore_index=True)
    metrics.to_csv(res_dir / "test_metrics.csv", index=False)
    pd.DataFrame(ply_rows).to_csv(res_dir / "model_summary.csv", index=False)
    phys = metrics.pivot(index="target", columns="model", values="R2")
    phys.to_csv(res_dir / "test_r2_physical.csv")
    metrics.pivot(index="target", columns="model", values="R2_transformed").to_csv(
        res_dir / "test_r2_transformed.csv")
    rel = 100 * metrics.pivot(index="target", columns="model", values="median_rel_err")
    rel.to_csv(res_dir / "test_median_rel_err_pct.csv")
    print("\nTest R2 in physical units (primary metric) - unseen stacking sequences")
    print(phys.round(4).to_string())
    print("\nTest median relative error [%]")
    print(rel.round(2).to_string())

    # ---------------------------------------------------------------- figures
    viz.plot_loss_curves(histories, fig_dir / "loss_curves.png")
    viz.plot_model_comparison(metrics, list(KEY_PLOTS), fig_dir / "model_comparison_r2.png",
                              metric="R2")
    viz.plot_model_comparison(metrics, list(KEY_PLOTS),
                              fig_dir / "model_comparison_r2_transformed.png",
                              metric="R2_transformed")
    for t, (label, log, symlog) in KEY_PLOTS.items():
        viz.plot_pred_vs_true(target_values(d_te, t), {k: v[t] for k, v in preds.items()}, label,
                              log=log, symlog=symlog, path=fig_dir / f"pred_vs_true_{t}.png")
        if t in ("buckling_inv", "delam_inv"):  # relative error undefined where 1/N = 0
            continue
        viz.plot_error_distribution(target_values(d_te, t), {k: v[t] for k, v in preds.items()},
                                    label, path=fig_dir / f"error_dist_{t}.png")

    # generalisation breakdown of the best DL model
    best = max(archs, key=lambda a: metrics[(metrics.model == a) &
                                             (metrics.target == "structural_sf")]["R2"].iloc[0])
    br = []
    for key in ("material", "n_plies", "load_type"):
        for val, sub in d_te.groupby(key):
            idx = sub.index.to_numpy()
            pp = {k: v[idx] for k, v in preds[best].items() if np.ndim(v) == 1}
            m = evaluate_predictions(sub, pp, ["structural_sf", "fpf_load", "fi_max", "A11"])
            br.append({"by": key, "value": val, "n": len(sub),
                       "structural_sf_median_rel_err": m.loc["structural_sf", "median_rel_err"],
                       "structural_sf_R2": m.loc["structural_sf", "R2"],
                       "fpf_load_median_rel_err": m.loc["fpf_load", "median_rel_err"],
                       "fpf_load_R2": m.loc["fpf_load", "R2"],
                       "fi_max_R2": m.loc["fi_max", "R2"]})
    pd.DataFrame(br).to_csv(res_dir / f"generalisation_breakdown_{best}.csv", index=False)
    with open(res_dir / "best_model.txt", "w") as f:
        f.write(best + "\n")
    print(f"\nBest DL model on structural safety factor (physical R2): {best}. "
          f"Results in {res_dir}")


if __name__ == "__main__":
    main()
