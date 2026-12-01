"""Failure criteria and first/last-ply failure checks."""

import numpy as np
import pytest

from laminate_surrogate import failure
from laminate_surrogate.analysis import analyze_laminate, progressive_failure
from laminate_surrogate.laminate import symmetric
from laminate_surrogate.materials import get_material

M = get_material("T300/5208")
LAM_UD = symmetric([0, 0], M)
H = LAM_UD.thickness


@pytest.mark.parametrize("crit", failure.CRITERIA)
def test_uniaxial_longitudinal_tension_and_compression(crit):
    r = analyze_laminate(LAM_UD, [100.0, 0, 0], criterion=crit, progressive=False)
    assert np.isclose(r["fpf_load"], M.Xt * H, rtol=1e-6)
    r = analyze_laminate(LAM_UD, [-100.0, 0, 0], criterion=crit, progressive=False)
    assert np.isclose(r["fpf_load"], M.Xc * H, rtol=1e-6)


@pytest.mark.parametrize("crit", failure.CRITERIA)
def test_transverse_tension_and_shear(crit):
    lam90 = symmetric([90, 90], M)
    r = analyze_laminate(lam90, [100.0, 0, 0], criterion=crit, progressive=False)
    assert np.isclose(r["fpf_load"], M.Yt * H, rtol=1e-6)
    r = analyze_laminate(LAM_UD, [0, 0, 50.0], criterion=crit, progressive=False)
    assert np.isclose(r["fpf_load"], M.S * H, rtol=1e-6)


def test_strength_ratio_puts_stress_on_failure_surface():
    rng = np.random.default_rng(1)
    sig = rng.normal(scale=80, size=(200, 3))
    eps = sig @ np.linalg.inv(np.diag([M.E1, M.E2, M.G12])).T  # strains (no Poisson)
    for crit in ("max_stress", "tsai_hill", "tsai_wu"):
        R = failure.evaluate(crit, sig, eps, M).R
        fi_at_failure = failure.evaluate(crit, sig * R[:, None], eps * R[:, None], M).fi
        assert np.allclose(fi_at_failure, 1.0, rtol=1e-8), crit


def test_tsai_wu_known_point():
    # pure sigma2 compression equal to Yc lies on the Tsai-Wu surface
    fi = failure.tsai_wu(np.array([0.0, -M.Yc, 0.0]), M).fi
    assert np.isclose(fi, 1.0)


def test_failure_mode_classification():
    assert failure.failure_mode(np.array([1000, 0, 0.0]), M) == failure.FIBRE
    assert failure.failure_mode(np.array([0, 30, 0.0]), M) == failure.MATRIX


def test_critical_ply_and_safety_factor():
    lam = symmetric([0, 90], M)
    r = analyze_laminate(lam, [100.0, 0, 0])
    assert lam.angles[r["critical_ply"]] == 90  # transverse cracking first
    assert np.isclose(r["safety_factor"], r["fpf_load"] / 100.0)


def test_progressive_failure_cross_ply():
    lam = symmetric([0, 90], M)
    pr = progressive_failure(lam, [100.0, 0, 0])
    assert pr.lpf_load_factor > pr.fpf_load_factor
    # after the 90° plies fail, the 0° plies carry the load: LPF ~ Xt * t0 (within Poisson effects)
    t0 = 2 * M.t_ply
    assert 0.75 * M.Xt * t0 < pr.lpf_load_factor * 100 < 1.05 * M.Xt * t0


def test_progressive_failure_unidirectional_equals_fpf():
    pr = progressive_failure(LAM_UD, [100.0, 0, 0])
    assert np.isclose(pr.lpf_load_factor, pr.fpf_load_factor)
