"""Physical-consistency checks for the solver fixes and the surrogate architectures."""

import numpy as np
import torch

from laminate_surrogate.analysis import analyze_laminate, corner_displacement, progressive_failure
from laminate_surrogate.dataset import generate_dataset
from laminate_surrogate.laminate import symmetric
from laminate_surrogate.materials import get_material, sample_material
from laminate_surrogate.models import ARCHITECTURES, LOAD_FEATURES, STIFFNESS_TARGETS
from laminate_surrogate.preprocessing import SCALAR_FEATURES, SCALAR_TARGETS, Preprocessor
from laminate_surrogate.training import model_dims


def test_displacement_independent_of_shear_sign():
    m = get_material("IM7/8552")
    lam_p, lam_m = symmetric([0, 30, 45, 90], m), symmetric([0, -30, -45, 90], m)
    for N in ([300, 0, 150], [200, -80, 90], [0, 0, 120]):
        Nm = [N[0], N[1], -N[2]]
        a = analyze_laminate(lam_p, N, progressive=False)["max_displacement"]
        b = analyze_laminate(lam_m, Nm, progressive=False)["max_displacement"]
        assert np.isclose(a, b, rtol=1e-10)
    # covers both diagonals: never smaller than either single-corner value
    e = np.array([1e-3, -4e-4, 2e-3])
    L = 500.0
    one = np.hypot(e[0] * L + 0.5 * e[2] * L, 0.5 * e[2] * L + e[1] * L)
    other = np.hypot(e[0] * L - 0.5 * e[2] * L, 0.5 * e[2] * L - e[1] * L)
    assert np.isclose(corner_displacement(e), max(one, other))


def test_progressive_strain_never_exceeds_collapse_limit():
    rng = np.random.default_rng(3)
    for _ in range(150):
        m = sample_material(rng)
        half = list(rng.choice([0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90],
                               size=int(rng.integers(2, 8))))
        lam = symmetric(half, m)
        N = rng.normal(size=3) * 300 * lam.thickness
        pr = progressive_failure(lam, N)
        assert pr.max_strain <= 0.05 * (1 + 1e-9)
        assert pr.lpf_load_factor >= pr.fpf_load_factor * (1 - 1e-12)


def test_xc_never_exceeds_xt_after_scatter():
    rng = np.random.default_rng(0)
    for _ in range(300):
        m = sample_material(rng, "T300/5208")
        assert m.Xc <= m.Xt * (1 + 1e-12)
        assert np.isclose(m.Xc / m.Xt, 1.0)


def _small():
    return generate_dataset(n_configs=40, n_load_cases=3, seed=11, n_workers=1, verbose=False)


def test_surrogate_stiffness_load_invariant_and_lpf_ge_fpf():
    df = _small()
    pre = Preprocessor(max_plies=24).fit(df)
    ply, sc = pre.transform_inputs(df)
    ply, sc = torch.from_numpy(ply), torch.from_numpy(sc)
    load_idx = [SCALAR_FEATURES.index(k) for k in LOAD_FEATURES]
    stiff = [list(SCALAR_TARGETS).index(k) for k in STIFFNESS_TARGETS]
    names = list(SCALAR_TARGETS)
    torch.manual_seed(0)
    for name, cls in ARCHITECTURES.items():
        model = cls(**model_dims(pre)).eval()
        model.set_stats(pre)
        with torch.no_grad():
            y1, _ = model(ply, sc)
            sc2 = sc.clone()
            sc2[:, load_idx] = torch.randn(len(sc2), len(load_idx)) * 3
            y2, _ = model(ply, sc2)
        assert torch.allclose(y1[:, stiff], y2[:, stiff], atol=1e-5), name
        raw = pre.inverse_scalar(y1.double().numpy())
        assert np.all(raw["lpf_load"] >= raw["fpf_load"] * (1 - 1e-5)), name
        N_mag = df["N_mag"].to_numpy()
        assert np.allclose(raw["fpf_load"], raw["safety_factor"] * N_mag, rtol=1e-4), name
        assert names  # keep names referenced


def test_surrogate_proportional_load_scaling_invariance():
    """N -> 2N: stiffness, FPF/LPF/buckling loads unchanged, SF halves,
    strain and displacement double (for every architecture, untrained)."""
    from laminate_surrogate.evaluation import _scaled
    from laminate_surrogate.training import Surrogate
    df = _small()
    pre = Preprocessor(max_plies=24).fit(df)
    torch.manual_seed(1)
    for name, cls in ARCHITECTURES.items():
        model = cls(**model_dims(pre))
        model.set_stats(pre)
        s = Surrogate(model, pre, name)
        p1, p2 = s.predict(df), s.predict(_scaled(df, 2.0))
        for k in ("A11", "D11", "Ex", "fpf_load", "lpf_load", "buckling_load"):
            assert np.allclose(p1[k], p2[k], rtol=1e-4), (name, k)
        assert np.allclose(p2["safety_factor"], 0.5 * p1["safety_factor"], rtol=1e-4), name
        for k in ("max_abs_strain", "max_displacement"):
            assert np.allclose(p2[k], 2 * p1[k], rtol=1e-4), (name, k)
        assert np.all(p1["structural_sf"] <= p1["safety_factor"] * (1 + 1e-9))


def _random_heads(model, seed=0):
    """Untrained models with non-trivial outputs everywhere (zero-initialised
    correction heads re-drawn at random)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.abs().sum() == 0:
                p.copy_(0.3 * torch.randn(p.shape, generator=g))


def test_failure_index_agrees_with_safety_factor():
    """No architecture can report 'failed' (SF < 1) and 'safe' (fi_max < 1) at once."""
    from laminate_surrogate.evaluation import fi_sf_inconsistency_rate
    from laminate_surrogate.training import Surrogate
    df = _small()
    pre = Preprocessor(max_plies=24).fit(df)
    torch.manual_seed(3)
    for name, cls in ARCHITECTURES.items():
        model = cls(**model_dims(pre))
        model.set_stats(pre)
        _random_heads(model)
        for c in (0.2, 1.0, 5.0):  # covers SF on both sides of 1
            from laminate_surrogate.evaluation import _scaled
            p = Surrogate(model, pre, name).predict(_scaled(df, c))
            assert fi_sf_inconsistency_rate(p["safety_factor"], p["fi_max"]) == 0.0, (name, c)
    assert fi_sf_inconsistency_rate(df["safety_factor"], df["fi_max"]) == 0.0
    # ensembles (members disagreeing on SF) keep the relation as well
    from laminate_surrogate.evaluation import _scaled
    members = []
    for seed in (5, 6, 7):
        m = ARCHITECTURES["physics"](**model_dims(pre))
        m.set_stats(pre)
        _random_heads(m, seed)
        members.append(m)
    for c in (0.5, 1.0, 2.0):
        p = Surrogate(members, pre, "physics").predict(_scaled(df, c))
        assert fi_sf_inconsistency_rate(p["safety_factor"], p["fi_max"]) == 0.0, c


def test_learned_residual_stress_is_self_equilibrated():
    from laminate_surrogate.evaluation import residual_force_MPa, z_symmetry_error
    from laminate_surrogate.models import PhysicsInformedSurrogate, project_self_equilibrated
    from laminate_surrogate.training import Surrogate
    df = _small()
    pre = Preprocessor(max_plies=24).fit(df)
    model = PhysicsInformedSurrogate(**model_dims(pre))
    model.set_stats(pre)
    _random_heads(model, 1)
    res = Surrogate(model, pre, "physics").residual_stress(df)
    assert np.abs(res).max() > 1.0  # non-trivial field
    assert np.median(residual_force_MPa(df, res)) < 1e-3
    assert residual_force_MPa(df, res).max() < 1e-2
    n = 24
    z = np.array([[(k + 0.5) / m - 0.5 if k < m else 0 for k in range(n)]
                  for m in df["n_plies"].to_numpy(int)])
    assert np.all(z_symmetry_error(df, res[..., 0], res[..., 1], res[..., 2]) < 1e-3)
    # an already self-equilibrated field is left unchanged
    ply, _ = pre.transform_inputs(df)
    a = torch.from_numpy(ply).double()
    w = a[..., 4] * a[..., 6]
    r0 = torch.from_numpy(res).double()
    r1 = project_self_equilibrated(r0, a[..., 0], a[..., 1], w)
    assert torch.allclose(r0, r1, atol=1e-4)


def test_inverse_buckling_target():
    from laminate_surrogate.preprocessing import (BUCKLING_CAP, _fwd, _inv, buckling_inv,
                                                  derive_buckling)
    b = np.array([12.0, 350.0, 9.9e5, BUCKLING_CAP])
    q = buckling_inv(b)
    assert np.allclose(q[:3], 1 / b[:3]) and q[3] == 0.0
    assert np.allclose(_inv(_fwd(q, "inv"), "inv"), q)
    assert _inv(np.array([-0.5]), "inv")[0] == 0.0  # never negative
    res = {"buckling_inv": q, "safety_factor": np.full(4, 2.0)}
    derive_buckling(res, np.full(4, 100.0))
    assert np.isinf(res["buckling_load"][3]) and np.allclose(res["buckling_load"][:3], b[:3])
    assert np.allclose(res["structural_sf"], np.minimum(2.0, b / 100.0))
