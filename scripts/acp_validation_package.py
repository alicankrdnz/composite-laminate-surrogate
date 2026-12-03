"""Independent FE check of the CLT solver: input data and expected results for
Ansys Composite PrepPost (ACP) + Mechanical.

For a few laminates it writes, to ``results/acp_validation/``:

* ``material_<name>.csv``   ply material card (Engineering Data fields)
* ``case_<id>_layup.csv``   ply table, ply 1 = bottom (z = -h/2)
* ``case_<id>_plies.csv``   expected ply stresses, failure indices and
                            reserve factors (mechanical only and with the
                            cure residual stresses)
* ``summary.csv``           laminate-level expected results per case
* ``cases.json``            everything above in one file

The expected values come from the project's own solver (``analyze_laminate``)
on the *nominal* material at 21 °C, dry, without the hidden specimen scatter;
the surrogate prediction is listed alongside for reference only.
Usage: python scripts/acp_validation_package.py [--config configs/thesis.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from laminate_surrogate import buckling, clt  # noqa: E402
from laminate_surrogate.analysis import BUCKLING_PANEL, analyze_laminate, condition  # noqa: E402
from laminate_surrogate.config import load_config, resolve  # noqa: E402
from laminate_surrogate.failure import CRITERIA  # noqa: E402
from laminate_surrogate.laminate import symmetric  # noqa: E402
from laminate_surrogate.materials import ROOM_DRY, get_material  # noqa: E402

# id, description, material, half stack (bottom -> mid-plane), N = (Nx, Ny, Nxy) [N/mm]
CASES = [
    ("A", "quasi-isotropic reference, optimisation load", "IM7/8552",
     [0, 45, -45, 90, 0, 45, -45, 90], (600.0, 200.0, 100.0)),
    ("B", "lightest CLT-feasible Pareto design, optimisation load", "IM7/8552",
     [0, 45, 0, 45, 0, 0, 45, 0, 0, 45, 0], (600.0, 200.0, 100.0)),
    ("C", "buckling-critical panel: compression + shear (D16, D26 != 0)", "IM7/8552",
     [45, -45, 0, 0, 90, 0], (-12.0, -4.0, 3.2)),
]
NU23 = 0.45  # out-of-plane Poisson ratio (not used by CLT; needed by the shell's G23)


def material_card(m) -> pd.DataFrame:
    g23 = m.E2 / (2 * (1 + NU23))
    rows = [
        ("Density", m.rho * 1e-12, "t/mm^3", "Density"),
        ("E1", m.E1, "MPa", "Orthotropic Elasticity: Young's Modulus X"),
        ("E2", m.E2, "MPa", "Young's Modulus Y"),
        ("E3", m.E2, "MPa", "Young's Modulus Z (transverse isotropy, = E2)"),
        ("nu12", m.nu12, "-", "Poisson's Ratio XY"),
        ("nu23", NU23, "-", "Poisson's Ratio YZ (assumed; no effect on CLT)"),
        ("nu13", m.nu12, "-", "Poisson's Ratio XZ (= nu12)"),
        ("G12", m.G12, "MPa", "Shear Modulus XY"),
        ("G23", g23, "MPa", "Shear Modulus YZ (= E2 / 2(1+nu23))"),
        ("G13", m.G12, "MPa", "Shear Modulus XZ (= G12)"),
        ("Xt", m.Xt, "MPa", "Orthotropic Stress Limits: Tensile X"),
        ("Yt", m.Yt, "MPa", "Tensile Y"),
        ("Zt", m.Yt, "MPa", "Tensile Z (= Yt)"),
        ("Xc", -m.Xc, "MPa", "Compressive X (negative in Ansys)"),
        ("Yc", -m.Yc, "MPa", "Compressive Y (negative in Ansys)"),
        ("Zc", -m.Yc, "MPa", "Compressive Z (negative in Ansys)"),
        ("S12", m.S, "MPa", "Shear XY"),
        ("S23", m.S_T, "MPa", "Shear YZ = transverse shear strength S_T = Yc / (2 tan 53 deg), "
                              "used by Hashin matrix compression"),
        ("S13", m.S, "MPa", "Shear XZ (= S12)"),
        ("alpha1", m.alpha1, "1/K", "Orthotropic Secant CTE X"),
        ("alpha2", m.alpha2, "1/K", "CTE Y"),
        ("alpha3", m.alpha2, "1/K", "CTE Z (= alpha2)"),
        ("T_ref", m.T_sf, "degC", "Zero-thermal-strain (reference) temperature = cure temperature"),
        ("t_ply", m.t_ply, "mm", "Fabric thickness in ACP"),
        ("Tsai-Wu XY coupling", -1.0, "-", "Ansys Cxy; F12 = -0.5 sqrt(F11 F22) as in the solver"),
    ]
    return pd.DataFrame(rows, columns=["property", "value", "unit", "ansys_field / note"])


def run_case(cid, desc, mat_name, half, N, surrogate=None):
    m = get_material(mat_name)
    lam = symmetric(half, m, name=cid)
    full = analyze_laminate(lam, N, env=ROOM_DRY, thermal=True)     # as in the dataset
    mech = analyze_laminate(lam, N, env=ROOM_DRY, thermal=False)    # pure CLT, no residuals
    lc = condition(lam, ROOM_DRY, thermal=True)
    res_t = clt.solve(lc, (0, 0, 0), (0, 0, 0), clt.abd_matrices(lc), residual=True)

    layup = pd.DataFrame({"ply": np.arange(1, lam.n_plies + 1), "angle_deg": lam.angles,
                          "thickness_mm": lam.thicknesses, "z_bottom_mm": lam.z[:-1],
                          "z_top_mm": lam.z[1:]})
    plies = layup[["ply", "angle_deg"]].copy()
    for lab, out in (("mech", mech), ("total", full)):
        s = out["ply_stress_local"]
        plies[f"s1_{lab}_MPa"], plies[f"s2_{lab}_MPa"], plies[f"t12_{lab}_MPa"] = s.T
    s_res = res_t.stress_local.mean(axis=1)
    plies["s1_residual_MPa"], plies["s2_residual_MPa"], plies["t12_residual_MPa"] = s_res.T
    for crit in CRITERIA:
        plies[f"{crit}_fi_mech"] = mech[f"{crit}_ply_fi"]
        plies[f"{crit}_R_mech"] = mech[f"{crit}_ply_R"]
        plies[f"{crit}_IRF_mech"] = 1.0 / mech[f"{crit}_ply_R"]
    plies["hashin_fi_total"] = full["hashin_ply_fi"]
    plies["hashin_R_total"] = full["hashin_ply_R"]

    D = full["D"]
    s = {
        "case": cid, "description": desc, "material": mat_name,
        "stacking": lam.stacking_string(), "n_plies": lam.n_plies,
        "thickness_mm": lam.thickness, "Nx": N[0], "Ny": N[1], "Nxy": N[2],
        "eps_x": mech["eps0"][0], "eps_y": mech["eps0"][1], "gamma_xy": mech["eps0"][2],
        "Ex_MPa": full["Ex"], "Ey_MPa": full["Ey"], "Gxy_MPa": full["Gxy"], "nuxy": full["nuxy"],
        "A11": full["A"][0, 0], "A22": full["A"][1, 1], "A12": full["A"][0, 1],
        "A66": full["A"][2, 2], "D11": D[0, 0], "D22": D[1, 1], "D12": D[0, 1],
        "D66": D[2, 2], "D16": D[0, 2], "D26": D[1, 2],
    }
    for crit in CRITERIA:
        s[f"{crit}_SF_mech"] = mech[f"{crit}_R_min"]
        s[f"{crit}_IRF_mech"] = 1.0 / mech[f"{crit}_R_min"]
        s[f"{crit}_critical_ply_mech"] = mech[f"{crit}_critical_ply"] + 1
        s[f"{crit}_mode_mech"] = mech[f"{crit}_critical_mode"]
    s["hashin_SF_with_residual"] = full["safety_factor"]
    s["hashin_critical_ply_with_residual"] = full["critical_ply"] + 1
    s["buckling_panel_mm"] = f"{BUCKLING_PANEL[0]:g} x {BUCKLING_PANEL[1]:g}"
    lam_cr = buckling.buckling_load_factor(
        buckling.reduced_bending_stiffness(full["A"], full["B"], D), tuple(N), *BUCKLING_PANEL)
    s["buckling_load_factor"] = lam_cr
    s["delamination_load_factor"] = full.get("delamination_load_factor", np.nan)
    s["structural_sf"] = full["structural_sf"]
    s["governing_mode"] = full["governing_mode"]
    if surrogate is not None:
        from laminate_surrogate.training import design_frame
        p = surrogate.predict(design_frame([lam], N, surrogate.pre.max_plies, ROOM_DRY))
        s["surrogate_safety_factor"] = float(p["safety_factor"][0])
        s["surrogate_structural_sf"] = float(p["structural_sf"][0])
    return s, layup, plies, m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(resolve("configs/thesis.yaml")))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    res_dir = resolve(cfg["paths"]["results"])
    out = Path(args.out) if args.out else res_dir / "acp_validation"
    out.mkdir(parents=True, exist_ok=True)

    sur = None
    try:
        from laminate_surrogate.training import Surrogate
        best = (res_dir / "best_model.txt").read_text().strip()
        sur = Surrogate.load(resolve(cfg["paths"]["models"]) / f"{best}.pt")
    except Exception as exc:  # the package does not need the surrogate
        print(f"surrogate not loaded ({exc}); expected values only")

    summary, bundle, mats = [], {}, {}
    for cid, desc, mat, half, N in CASES:
        s, layup, plies, m = run_case(cid, desc, mat, half, N, sur)
        layup.to_csv(out / f"case_{cid}_layup.csv", index=False)
        plies.to_csv(out / f"case_{cid}_plies.csv", index=False, float_format="%.6g")
        summary.append(s)
        mats[mat] = m
        bundle[cid] = {"summary": s, "layup": layup.to_dict("list"),
                       "plies": plies.to_dict("list")}
        print(f"case {cid}: {s['stacking']}  Hashin SF (mech) {s['hashin_SF_mech']:.4f}  "
              f"buckling {s['buckling_load_factor']:.4g}  structural {s['structural_sf']:.4f}")
    for name, m in mats.items():
        material_card(m).to_csv(out / f"material_{name.replace('/', '-')}.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False, float_format="%.6g")
    with open(out / "cases.json", "w") as f:
        json.dump(bundle, f, indent=1, default=float)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
