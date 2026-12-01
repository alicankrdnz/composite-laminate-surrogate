"""Verification of the CLT solver against closed-form results."""

import numpy as np
import pytest

from laminate_surrogate import clt
from laminate_surrogate.laminate import Laminate, symmetric
from laminate_surrogate.materials import Lamina, get_material, material_at_vf

E, NU = 70000.0, 0.3
ISO = Lamina("iso", E, E, E / (2 * (1 + NU)), NU, 300, 300, 300, 300, 200, 2700, 0.5, 0.5)


def test_isotropic_plate_matches_plate_theory():
    lam = Laminate([0, 37, -71, 90], ISO)
    abd = clt.abd_matrices(lam)
    h = lam.thickness
    assert np.isclose(abd.A[0, 0], E * h / (1 - NU ** 2))
    assert np.isclose(abd.A[0, 1], NU * E * h / (1 - NU ** 2))
    assert np.isclose(abd.A[2, 2], E / (2 * (1 + NU)) * h)
    assert np.isclose(abd.D[0, 0], E * h ** 3 / (12 * (1 - NU ** 2)))
    assert np.allclose(abd.B, 0, atol=1e-6)


def test_qbar_rotation_identities():
    m = get_material("T300/5208")
    Q = clt.reduced_stiffness(m)
    assert np.allclose(clt.transformed_stiffness(Q, 0.0), Q)
    Q90 = clt.transformed_stiffness(Q, 90.0)
    assert np.isclose(Q90[0, 0], Q[1, 1]) and np.isclose(Q90[1, 1], Q[0, 0])
    # +theta / -theta: shear coupling terms change sign
    Qp, Qm = clt.transformed_stiffness(Q, 30.0), clt.transformed_stiffness(Q, -30.0)
    assert np.isclose(Qp[0, 2], -Qm[0, 2]) and np.isclose(Qp[0, 0], Qm[0, 0])
    # tensor invariant U1-type: Qb11 + Qb22 + 2 Qb12 is rotation invariant
    for th in (15, 45, 72):
        Qb = clt.transformed_stiffness(Q, th)
        assert np.isclose(Qb[0, 0] + Qb[1, 1] + 2 * Qb[0, 1], Q[0, 0] + Q[1, 1] + 2 * Q[0, 1])


def test_quasi_isotropic_laminate_is_in_plane_isotropic():
    lam = symmetric([0, 45, -45, 90], get_material("AS4/3501-6"))
    A = clt.abd_matrices(lam).A
    assert np.isclose(A[0, 0], A[1, 1])
    assert np.isclose(A[2, 2], 0.5 * (A[0, 0] - A[0, 1]))
    assert abs(A[0, 2]) < 1e-9 * A[0, 0] and abs(A[1, 2]) < 1e-9 * A[0, 0]
    eff = clt.effective_properties(lam)
    assert np.isclose(eff.Ex, eff.Ey)


def test_unsymmetric_cross_ply_has_coupling():
    lam = Laminate([0, 90], get_material("T300/5208"))
    B = clt.abd_matrices(lam).B
    assert abs(B[0, 0]) > 0 and np.isclose(B[0, 0], -B[1, 1])


def test_equilibrium_and_stress_transformation():
    m = get_material("IM7/8552")
    lam = symmetric([0, 30, -60, 90, 45], m)
    N = np.array([300.0, -120.0, 80.0])
    res = clt.solve(lam, N)
    # integrate global ply stresses through the thickness -> must equal N
    t = lam.thicknesses
    N_int = (res.stress_global.mean(axis=1) * t[:, None]).sum(0)
    assert np.allclose(N_int, N, rtol=1e-9)
    # sigma_global == Qbar @ eps_global
    abd = clt.abd_matrices(lam)
    sg = np.einsum("kij,kpj->kpi", abd.Qbar, res.strain_global)
    assert np.allclose(sg, res.stress_global, rtol=1e-9, atol=1e-9)


def test_bending_curvature():
    lam = Laminate([0, 0, 0, 0], ISO)
    M = np.array([10.0, 0, 0])
    res = clt.solve(lam, [0, 0, 0], M)
    D11 = clt.abd_matrices(lam).D[0, 0]
    D12 = clt.abd_matrices(lam).D[0, 1]
    kx = M[0] * D11 / (D11 ** 2 - D12 ** 2)
    assert np.isclose(res.kappa[0], kx)
    assert np.allclose(res.eps0, 0, atol=1e-15)


def test_material_vf_scaling_consistent():
    m = get_material("IM7/8552")
    same = material_at_vf("IM7/8552", m.Vf)
    assert np.isclose(same.E1, m.E1) and np.isclose(same.E2, m.E2)
    hi = material_at_vf("IM7/8552", m.Vf + 0.05)
    assert hi.E1 > m.E1 and hi.E2 > m.E2 and hi.Xt > m.Xt


def test_invalid_material_rejected():
    with pytest.raises(ValueError):
        Lamina("bad", 1000, 1000, 400, 1.5, 1, 1, 1, 1, 1, 1, 0.1, 0.5).validate()
