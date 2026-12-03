"""Stage 3 - example laminate cases (CLT vs surrogate), engineering plots and the
computational speed-up benchmark.

Usage:
    python scripts/validate_examples.py [--config ...] [--model cnn]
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

from laminate_surrogate import visualization as viz  # noqa: E402
from laminate_surrogate.analysis import analyze_laminate, failure_index_sweep  # noqa: E402
from laminate_surrogate.config import load_config, resolve  # noqa: E402
from laminate_surrogate.failure import CRITERIA, failure_envelope  # noqa: E402
from laminate_surrogate.laminate import Laminate, symmetric  # noqa: E402
from laminate_surrogate.materials import Environment, get_material, material_at_vf  # noqa: E402
from laminate_surrogate.preprocessing import BUCKLING_CAP  # noqa: E402
from laminate_surrogate.training import Surrogate, design_frame  # noqa: E402

EXAMPLES = [
    # name, material, half stack, load [Nx, Ny, Nxy] N/mm[, service environment]
    ("Quasi-isotropic skin, uniaxial tension", "IM7/8552", [0, 45, -45, 90, 0, 45, -45, 90],
     [900.0, 0.0, 0.0]),
    ("Cross-ply, biaxial load", "T300/5208", [0, 90, 0, 90, 0, 90], [400.0, 250.0, 0.0]),
    ("Torsion tube wall (±45), shear", "AS4/3501-6", [45, -45, 45, -45, 45, -45],
     [0.0, 0.0, 350.0]),
    ("FS monocoque side panel, combined", "IM7/8552", [0, 0, 45, -45, 90, 0, 30, -30],
     [500.0, -150.0, 200.0]),
    ("E-glass fairing, compression + shear", "E-glass/epoxy", [0, 60, -60, 90, 60, -60],
     [-200.0, 0.0, 120.0]),
    # Kevlar/epoxy cracks under the cure stresses alone when bone-dry at room
    # temperature (FPF = 0); in service it is moisture-conditioned (1 % ~ 50 % RH)
    ("Kevlar impact layer, tension (21 °C, 1 % moisture)", "Kevlar49/epoxy",
     [0, 90, 45, -45, 0], [250.0, 100.0, 0.0], Environment(21.0, 1.0)),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--model", default=None, help="architecture (default: best_model.txt)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    res_dir = resolve(cfg["paths"]["results"])
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    model_dir = resolve(cfg["paths"]["models"])
    arch = args.model or (res_dir / "best_model.txt").read_text().strip()
    sur = Surrogate.load(model_dir / f"{arch}.pt")
    max_plies = sur.pre.max_plies
    print(f"Surrogate: {arch}")

    # ------------------------------------------------------------ examples
    rows = []
    for i, (name, mat, half, N, *rest) in enumerate(EXAMPLES):
        env = rest[0] if rest else None
        lam = symmetric(half, get_material(mat))
        ref = analyze_laminate(lam, N, criterion=cfg["dataset"]["criterion"], env=env)
        p = sur.predict(design_frame([lam], N, max_plies, env))
        r = {"case": name, "material": mat, "stacking": lam.stacking_string(),
             "Nx,Ny,Nxy [N/mm]": str(N)}
        for k, label in (("fi_max", "max FI"), ("safety_factor", "SF"),
                         ("structural_sf", "structural SF"), ("collapse_sf", "collapse SF"),
                         ("buckling_load", "buckling load"),
                         ("delamination_load", "delamination load"),
                         ("fpf_load", "FPF load"), ("lpf_load", "LPF load"),
                         ("A11", "A11"), ("D11", "D11"), ("max_displacement", "disp")):
            truth = ref[k] if k in ref else (ref["A"][0, 0] if k == "A11" else ref["D"][0, 0])
            if k in ("buckling_load", "delamination_load") and truth >= BUCKLING_CAP * (1 - 1e-9):
                truth = np.inf  # the load cannot buckle / delaminate the plate
            pred_k = float(p[k][0])
            r[f"{label} CLT"] = truth
            r[f"{label} surrogate"] = pred_k
            if np.isinf(truth) or np.isinf(pred_k):  # "no buckling" agreement only
                r[f"{label} err %"] = 0.0 if truth == pred_k else np.nan
            else:
                r[f"{label} err %"] = 100 * (pred_k - truth) / abs(truth)
        r["critical ply CLT"] = ref["critical_ply"]
        r["critical ply surrogate"] = int(p["critical_ply"][0])
        r["critical ply same angle"] = bool(
            np.isclose(lam.angles[ref["critical_ply"]], lam.angles[int(p["critical_ply"][0])]))
        rows.append(r)

        stem = f"example_{i + 1}"
        viz.plot_stacking_sequence(lam, path=fig_dir / f"{stem}_stacking.png",
                                   title=f"{name}\n{lam.stacking_string()} {mat}")
        sp = np.stack([p["ply_s1"][0], p["ply_s2"][0], p["ply_t12"][0]], -1)
        viz.plot_ply_stresses(lam, ref["ply_stress_local"], sp,
                              path=fig_dir / f"{stem}_ply_stresses.png", title=name)
        scales = np.linspace(0.05, 1.6 * ref["safety_factor"], 60)
        fi = failure_index_sweep(lam, N, scales, cfg["dataset"]["criterion"], env=env)
        # surrogate max-FI along the same load path (inside the training stress range only)
        s_avg = np.linalg.norm(N) * scales / lam.thickness
        ok = (s_avg >= cfg["dataset"]["stress_range"][0]) & (s_avg <= cfg["dataset"]["stress_range"][1])
        sp_fi = sur.predict(design_frame([lam] * int(ok.sum()), [0, 0, 0], max_plies, env).assign(
            Nx=N[0] * scales[ok], Ny=N[1] * scales[ok], Nxy=N[2] * scales[ok],
            N_mag=np.linalg.norm(N) * scales[ok]))["fi_max"] if ok.any() else None
        viz.plot_fi_vs_load(scales, fi, lam, cfg["dataset"]["criterion"],
                            fpf_scale=ref["safety_factor"],
                            surrogate=(scales[ok], sp_fi) if ok.any() else None,
                            path=fig_dir / f"{stem}_fi_vs_load.png")
    ex = pd.DataFrame(rows)
    ex.to_csv(res_dir / "example_cases.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(ex[["case", "SF CLT", "SF surrogate", "SF err %", "FPF load err %",
                  "LPF load err %", "critical ply same angle"]].round(3).to_string())

    # ----------------------------------------------------- failure envelopes
    m = get_material("IM7/8552")
    viz.plot_failure_envelopes(m, {c: failure_envelope(m, c) for c in CRITERIA},
                               path=fig_dir / "failure_envelopes_IM7.png")

    # ------------------------------------------------------ speed benchmark
    df = pd.read_csv(resolve(cfg["paths"]["dataset"]), nrows=4000)
    bench = df.sample(2000, random_state=0).reset_index(drop=True)
    lams = []
    for _, r in bench.iterrows():
        ang = r[[f"angle_{i:02d}" for i in range(max_plies)]].to_numpy(float)
        ang = ang[np.isfinite(ang)]
        mat = material_at_vf(r["material"], float(r["Vf"]), float(r["t_ply"]))
        lams.append((Laminate(ang, mat), r[["Nx", "Ny", "Nxy"]].to_numpy(float)))
    times = {}
    n_clt = 300
    t0 = time.perf_counter()
    for lam, N in lams[:n_clt]:
        analyze_laminate(lam, N, progressive=False)
    times["CLT: FPF (5 criteria) + buckling"] = 1e6 * (time.perf_counter() - t0) / n_clt
    t0 = time.perf_counter()
    for lam, N in lams[:n_clt]:
        analyze_laminate(lam, N, progressive=True)
    times["CLT: FPF + progressive LPF"] = 1e6 * (time.perf_counter() - t0) / n_clt
    for a in ("mlp", "resmlp", "cnn", "physics"):
        path = model_dir / f"{a}.pt"
        if not path.exists():
            continue
        s = Surrogate.load(path)
        s.predict(bench.iloc[:100])
        big = pd.concat([bench] * 5, ignore_index=True)  # 10,000 designs
        t0 = time.perf_counter()
        s.predict(big)
        times[f"surrogate {a} (batch 10k)"] = 1e6 * (time.perf_counter() - t0) / len(big)
        t0 = time.perf_counter()
        for i in range(100):
            s.predict(bench.iloc[i:i + 1])
        times[f"surrogate {a} (single design)"] = 1e6 * (time.perf_counter() - t0) / 100
    sp = pd.DataFrame({"method": list(times), "us_per_design": list(times.values())})
    base = times["CLT: FPF + progressive LPF"]
    sp["speedup_vs_CLT_progressive"] = base / sp["us_per_design"]
    sp.to_csv(res_dir / "speed_benchmark.csv", index=False)
    print("\nSpeed benchmark (µs per design):")
    print(sp.round(2).to_string(index=False))
    viz.plot_speedup(times, fig_dir / "speed_benchmark.png")
    with open(res_dir / "speed_benchmark.json", "w") as f:
        json.dump(times, f, indent=1)


if __name__ == "__main__":
    main()
