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
