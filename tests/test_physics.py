"""Tests for the thesis-level physics: thermal residual stresses, Hashin,
plate buckling, hidden manufacturing variability and solver fixes."""

import numpy as np
import pandas as pd

from laminate_surrogate import clt, failure
from laminate_surrogate.analysis import analyze_laminate
from laminate_surrogate.buckling import buckling_load_factor, reduced_bending_stiffness
from laminate_surrogate.dataset import generate_dataset, validate_dataset
from laminate_surrogate.laminate import Laminate, symmetric
from laminate_surrogate.materials import (CONSTITUENTS, MATERIAL_NAMES, Tolerances,
                                          get_material, material_at_vf, sample_specimen)

T300 = get_material("T300/5208")


# ------------------------------------------------------------------ package 1
def test_density_continuous_at_nominal_vf():
    for name in MATERIAL_NAMES:
        m = get_material(name)
        assert np.isclose(material_at_vf(name, m.Vf).rho, m.rho)
        c = CONSTITUENTS[name]
        lo, hi = material_at_vf(name, c.Vf_min), material_at_vf(name, c.Vf_max)
        assert (hi.rho > lo.rho) == (c.rho_f > c.rho_m)


def test_effective_properties_use_full_abd_inverse():
    lam = Laminate([0, 30, 90, -60], T300)  # unsymmetric, B != 0
    abd = clt.abd_matrices(lam)
    assert np.abs(abd.B).max() > 0
    eff = clt.effective_properties(lam, abd)
    # Ex = Nx / (h eps_x) for a free plate (curvatures allowed)
    res = clt.solve(lam, [1.0, 0, 0], abd=abd)
    assert np.isclose(eff.Ex, 1.0 / (lam.thickness * res.eps0[0]))
    # block inverse would be wrong here
    assert not np.isclose(eff.Ex, 1.0 / (lam.thickness * np.linalg.inv(abd.A)[0, 0]))
    sym = symmetric([0, 30, 90], T300)
    a = np.linalg.inv(clt.abd_matrices(sym).A)
    assert np.isclose(clt.effective_properties(sym).Ex, 1 / (sym.thickness * a[0, 0]))


def test_balanced_flag_from_layup():
    df = generate_dataset(n_configs=60, n_load_cases=1, seed=5, n_workers=1, verbose=False,
                          uncertainty=False)
    for _, r in df.iterrows():
        a = r[[f"angle_{i:02d}" for i in range(24)]].to_numpy(float)
        lam = Laminate(a[np.isfinite(a)], T300)
        assert r["balanced"] == int(lam.is_balanced())


# ------------------------------------------------------------- thermal / CLT
def test_cure_residual_stresses_self_equilibrated_and_signed():
    lam = symmetric([0, 90], T300)
    abd = clt.abd_matrices(lam)
    res = clt.solve(lam, (0, 0, 0), (0, 0, 0), abd, T300.dT_cure)
    t = lam.thicknesses[:, None]
    assert np.allclose((res.stress_global.mean(axis=1) * t).sum(0), 0, atol=1e-9)
    # cooling: matrix of every ply in transverse tension, fibres in compression
    assert np.all(res.stress_local[..., 1] > 0) and np.all(res.stress_local[..., 0] < 0)
    # single-orientation laminate: free thermal contraction -> no residual stress
    ud = symmetric([30, 30], T300)
    r2 = clt.solve(ud, (0, 0, 0), (0, 0, 0), None, T300.dT_cure)
    assert np.allclose(r2.stress_local, 0, atol=1e-9)


def test_residual_stress_lowers_transverse_strength_ratio():
    lam = symmetric([0, 90], T300)
    cold = analyze_laminate(lam, [100.0, 0, 0], thermal=True, progressive=False)
    free = analyze_laminate(lam, [100.0, 0, 0], thermal=False, progressive=False)
    assert cold["safety_factor"] < free["safety_factor"]
    assert lam.angles[cold["critical_ply"]] == 90


# ---------------------------------------------------------------- Hashin
def test_hashin_recovers_strengths_and_modes():
    m = get_material("IM7/8552")
    for sig, mode in (([m.Xt, 0, 0], failure.FIBRE), ([-m.Xc, 0, 0], failure.FIBRE),
                      ([0, m.Yt, 0], failure.MATRIX), ([0, -m.Yc, 0], failure.MATRIX),
                      ([0, 0, m.S], failure.MATRIX)):
        r = failure.hashin(np.array(sig, float), m)
        assert np.isclose(r.fi, 1.0) and np.isclose(r.R, 1.0) and r.mode == mode
    assert np.isclose(m.S_T, m.Yc / (2 * np.tan(np.deg2rad(53.0))))


def test_strength_ratio_with_residual_stress():
    m = get_material("AS4/3501-6")
    rng = np.random.default_rng(4)
    sig = rng.normal(scale=60, size=(300, 3))
    res = rng.normal(scale=10, size=(300, 3))
    for crit in failure.CRITERIA:
        r = failure.strength_ratio(crit, m, sig, res)
        ok = (r.R > 0) & (r.R < 1e3)
        f = failure.failure_index(crit, res[ok] + r.R[ok, None] * sig[ok], m)
        assert np.allclose(f, 1.0, atol=1e-6), crit
        # no smaller load factor reaches failure
        f_below = failure.failure_index(crit, res[ok] + 0.98 * r.R[ok, None] * sig[ok], m)
        assert np.all(f_below < 1.0), crit


# ---------------------------------------------------------------- buckling
def _iso_D(E=70000.0, nu=0.3, h=2.0):
    Dv = E * h ** 3 / (12 * (1 - nu ** 2))
    return Dv, np.array([[Dv, nu * Dv, 0], [nu * Dv, Dv, 0], [0, 0, (1 - nu) / 2 * Dv]])


def test_buckling_classical_solutions():
    Dv, D = _iso_D()
    b = 200.0
    k = np.pi ** 2 * Dv / b ** 2
    assert np.isclose(buckling_load_factor(D, [-1, 0, 0], b, b) / k, 4.0, rtol=1e-6)
    assert abs(buckling_load_factor(D, [0, 0, 1], b, b) / k - 9.34) < 0.05  # shear
    assert np.isinf(buckling_load_factor(D, [5, 2, 0], b, b))  # tension never buckles
    # specially orthotropic Navier solution, a = 2b
    D2 = np.diag([20000.0, 3000.0, 2500.0])
    D2[0, 1] = D2[1, 0] = 1500.0
    a, bb = 400.0, 200.0
    nav = min(np.pi ** 2 * (D2[0, 0] * (m / a) ** 4 + 2 * (D2[0, 1] + 2 * D2[2, 2])
                            * (m / a) ** 2 / bb ** 2 + D2[1, 1] / bb ** 4) / (m / a) ** 2
              for m in range(1, 8))
    assert np.isclose(buckling_load_factor(D2, [-1, 0, 0], a, bb), nav, rtol=1e-6)


def test_buckling_shear_sign_and_reduced_stiffness():
    lam = symmetric([45, 45, 0], T300)  # D16, D26 != 0
    D = clt.abd_matrices(lam).D
    lp, lm = (buckling_load_factor(D, [0, 0, s]) for s in (1.0, -1.0))
    assert not np.isclose(lp, lm)  # bend-twist coupling: shear sign matters
    mirror = symmetric([-45, -45, 0], T300)
    assert np.isclose(buckling_load_factor(clt.abd_matrices(mirror).D, [0, 0, -1.0]), lp)
    unsym = Laminate([0, 90], T300)
    abd = clt.abd_matrices(unsym)
    Ds = reduced_bending_stiffness(abd.A, abd.B, abd.D)
    assert Ds[0, 0] < abd.D[0, 0]


def test_structural_safety_factor():
    lam = symmetric([0, 45, -45, 90], get_material("IM7/8552"))
    r = analyze_laminate(lam, [-200.0, 0, 0], progressive=False)
    assert r["structural_sf"] == min(r["safety_factor"], r["buckling_load_factor"])
    t = analyze_laminate(lam, [200.0, 0, 0], progressive=False)
    assert t["governing_mode"] == "material"  # tension: no buckling


# ------------------------------------------------------ hidden variability
def test_specimen_tolerances_statistics():
    rng = np.random.default_rng(0)
    nom = material_at_vf("IM7/8552", 0.6, 0.15)
    tol = Tolerances()
    ang = np.array([0, 45, -45, 90] * 2, float)
    t = np.full(8, 0.15)
    xt, yt, dev, th = [], [], [], []
    for _ in range(3000):
        m, a, tt = sample_specimen(rng, nom, ang, t, tol)
        assert m.Xc <= m.Xt * (1 + 1e-12)
        xt.append(m.Xt / nom.Xt)
        yt.append(m.Yt / nom.Yt)
        dev.append(a - ang)
        th.append(tt / t)
    assert abs(np.std(np.ravel(dev)) - tol.angle_sd_deg) < 0.05
    assert abs(np.std(np.ravel(th)) - tol.thickness_cv) < 0.003
    assert abs(np.std(yt) - tol.matrix_strength_cv) < 0.01
    assert abs(np.mean(yt) - 1) < 0.01 and abs(np.mean(xt) - 1) < 0.01
    # no variability -> the nominal design itself
    m0, a0, t0 = sample_specimen(rng, nom, ang, t, Tolerances.none())
    assert m0 == nom and np.array_equal(a0, ang) and np.array_equal(t0, t)


def test_dataset_inputs_nominal_labels_specimen():
    kw = dict(n_configs=30, n_load_cases=2, seed=8, n_workers=1, verbose=False)
    noisy, clean = generate_dataset(**kw), generate_dataset(**kw, uncertainty=False)
    assert all(validate_dataset(noisy).values())
    key = ["config_id", "load_case"]
    m = noisy.merge(clean, on=key, suffixes=("", "_c"))
    inputs = ["E1", "Xt", "t_ply", "thickness", "Nx", "angle_00", "angle_03"]
    for c in inputs:  # identical nominal inputs ...
        assert np.allclose(m[c].fillna(0), m[c + "_c"].fillna(0)), c
    # ... but different (specimen) ground truth
    assert not np.allclose(m["safety_factor"], m["safety_factor_c"])
    assert (noisy["act_angle_dev_rms"] > 0).all() and (clean["act_angle_dev_rms"] == 0).all()
    assert (noisy["act_B_norm"] > 0).all()


def test_physics_consistency_metrics_ground_truth():
    from laminate_surrogate.evaluation import ground_truth_consistency
    df = generate_dataset(n_configs=30, n_load_cases=2, seed=9, n_workers=1, verbose=False,
                          uncertainty=False, thermal=False)
    g = ground_truth_consistency(df)
    assert g["lpf_lt_fpf_rate"] == 0 and g["voigt_violation_rate"] == 0
    assert g["equilibrium_error_pct"] < 1e-4  # nominal, symmetric -> exact
    assert g["z_symmetry_error_MPa"] < 1e-6
    noisy = generate_dataset(n_configs=30, n_load_cases=2, seed=9, n_workers=1,
                             verbose=False)
    assert ground_truth_consistency(noisy)["z_symmetry_error_MPa"] > 0.01
    assert isinstance(df, pd.DataFrame)
