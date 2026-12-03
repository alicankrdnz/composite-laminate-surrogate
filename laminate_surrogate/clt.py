"""Classical Laminate Theory (CLT) solver.

Implements the Kirchhoff plate kinematics for thin laminates:

    {N}   [A  B] {eps0 }
    { } = [    ] {     }
    {M}   [B  D] {kappa}

with
    A = sum_k Qbar_k (z_k - z_{k-1})
    B = 1/2 sum_k Qbar_k (z_k^2 - z_{k-1}^2)
    D = 1/3 sum_k Qbar_k (z_k^3 - z_{k-1}^3)

Engineering shear strains (gamma) are used. This module is fully independent
of the deep-learning code: it is the numerical ground truth of the framework.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .laminate import Laminate
from .materials import Lamina


# ---------------------------------------------------------------------------
# Lamina level
# ---------------------------------------------------------------------------
def reduced_stiffness(m: Lamina, E1=None, E2=None, G12=None, nu12=None) -> np.ndarray:
    """On-axis reduced stiffness matrix Q (3x3) [MPa].

    Optional overrides allow degraded properties (progressive failure).
    """
    E1 = m.E1 if E1 is None else E1
    E2 = m.E2 if E2 is None else E2
    G12 = m.G12 if G12 is None else G12
    nu12 = m.nu12 if nu12 is None else nu12
    nu21 = nu12 * E2 / E1
    d = 1.0 - nu12 * nu21
    return np.array([
        [E1 / d, nu12 * E2 / d, 0.0],
        [nu12 * E2 / d, E2 / d, 0.0],
        [0.0, 0.0, G12],
    ])


def transformed_stiffness(Q: np.ndarray, theta_deg) -> np.ndarray:
    """Off-axis stiffness Qbar for one or many angles.

    ``Q`` may be (3,3) or (n,3,3); ``theta_deg`` scalar or (n,). Returns
    (3,3) or (n,3,3).
    """
    th = np.deg2rad(np.atleast_1d(np.asarray(theta_deg, dtype=float)))
    Q = np.broadcast_to(Q, (th.size, 3, 3)) if Q.ndim == 2 else Q
    m, n = np.cos(th), np.sin(th)
    m2, n2 = m * m, n * n
    m4, n4, m2n2 = m2 * m2, n2 * n2, m2 * n2
    Q11, Q12, Q22, Q66 = Q[:, 0, 0], Q[:, 0, 1], Q[:, 1, 1], Q[:, 2, 2]

    Qb = np.empty((th.size, 3, 3))
    Qb[:, 0, 0] = Q11 * m4 + 2 * (Q12 + 2 * Q66) * m2n2 + Q22 * n4
    Qb[:, 0, 1] = (Q11 + Q22 - 4 * Q66) * m2n2 + Q12 * (m4 + n4)
    Qb[:, 1, 1] = Q11 * n4 + 2 * (Q12 + 2 * Q66) * m2n2 + Q22 * m4
    Qb[:, 0, 2] = (Q11 - Q12 - 2 * Q66) * m2 * m * n + (Q12 - Q22 + 2 * Q66) * m * n2 * n
    Qb[:, 1, 2] = (Q11 - Q12 - 2 * Q66) * m * n2 * n + (Q12 - Q22 + 2 * Q66) * m2 * m * n
    Qb[:, 2, 2] = (Q11 + Q22 - 2 * Q12 - 2 * Q66) * m2n2 + Q66 * (m4 + n4)
    Qb[:, 1, 0] = Qb[:, 0, 1]
    Qb[:, 2, 0] = Qb[:, 0, 2]
    Qb[:, 2, 1] = Qb[:, 1, 2]
    return Qb[0] if np.ndim(theta_deg) == 0 else Qb


def global_to_local_strain(eps_xy: np.ndarray, theta_deg) -> np.ndarray:
    """Rotate engineering strains (..., 3) [ex, ey, gxy] to ply axes [e1, e2, g12]."""
    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    m, n = np.cos(th), np.sin(th)
    ex, ey, gxy = eps_xy[..., 0], eps_xy[..., 1], eps_xy[..., 2]
    e1 = m * m * ex + n * n * ey + m * n * gxy
    e2 = n * n * ex + m * m * ey - m * n * gxy
    g12 = -2 * m * n * ex + 2 * m * n * ey + (m * m - n * n) * gxy
    return np.stack([e1, e2, g12], axis=-1)


def local_to_global_stress(sig_12: np.ndarray, theta_deg) -> np.ndarray:
    """Rotate ply stresses (..., 3) [s1, s2, t12] to laminate axes [sx, sy, txy]."""
    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    m, n = np.cos(th), np.sin(th)
    s1, s2, t12 = sig_12[..., 0], sig_12[..., 1], sig_12[..., 2]
    sx = m * m * s1 + n * n * s2 - 2 * m * n * t12
    sy = n * n * s1 + m * m * s2 + 2 * m * n * t12
    txy = m * n * s1 - m * n * s2 + (m * m - n * n) * t12
    return np.stack([sx, sy, txy], axis=-1)


# ---------------------------------------------------------------------------
# Laminate level
# ---------------------------------------------------------------------------
@dataclass
class ABD:
    A: np.ndarray  # [N/mm]
    B: np.ndarray  # [N]
    D: np.ndarray  # [N*mm]
    Qbar: np.ndarray  # (n,3,3) [MPa]
    Q: np.ndarray  # (n,3,3) on-axis [MPa]

    @property
    def matrix(self) -> np.ndarray:
        return np.block([[self.A, self.B], [self.B, self.D]])


def abd_matrices(lam: Laminate, Q_plies: Optional[np.ndarray] = None) -> ABD:
    """Compute A, B, D. ``Q_plies`` (n,3,3) overrides on-axis stiffness per ply."""
    if Q_plies is None:
        Q_plies = np.broadcast_to(reduced_stiffness(lam.material), (lam.n_plies, 3, 3)).copy()
    Qb = transformed_stiffness(Q_plies, lam.angles)
    z = lam.z
    dz1 = (z[1:] - z[:-1])[:, None, None]
    dz2 = (z[1:] ** 2 - z[:-1] ** 2)[:, None, None]
    dz3 = (z[1:] ** 3 - z[:-1] ** 3)[:, None, None]
    A = (Qb * dz1).sum(0)
    B = 0.5 * (Qb * dz2).sum(0)
    D = (Qb * dz3).sum(0) / 3.0
    # clean round-off (e.g. B of symmetric laminates)
    scale = np.abs(A).max() * lam.thickness
    B[np.abs(B) < 1e-12 * scale] = 0.0
    return ABD(A, B, D, Qb, Q_plies)


def residual_resultants(lam: Laminate, abd: ABD):
    """Force and moment resultants N_r [N/mm], M_r [N] of the free hygrothermal
    ply strains (``material.eps1_free/eps2_free``, see materials.at_environment)

        N_r = sum_k Qbar_k e_xy,k (z_k - z_{k-1})
        M_r = 1/2 sum_k Qbar_k e_xy,k (z_k^2 - z_{k-1}^2)

    Uses ``abd.Qbar`` so degraded plies (progressive failure) are handled.
    """
    e_xy = free_strain_global(lam.material, lam.angles)  # (n,3)
    z = lam.z
    f = np.einsum("kij,kj->ki", abd.Qbar, e_xy)
    N_r = (f * (z[1:] - z[:-1])[:, None]).sum(0)
    M_r = 0.5 * (f * (z[1:] ** 2 - z[:-1] ** 2)[:, None]).sum(0)
    return N_r, M_r


def free_strain_global(m: Lamina, theta_deg) -> np.ndarray:
    """Free hygrothermal ply strain [e_x, e_y, g_xy] (engineering shear)."""
    th = np.deg2rad(np.atleast_1d(np.asarray(theta_deg, float)))
    c, s_ = np.cos(th), np.sin(th)
    a1, a2 = m.eps1_free, m.eps2_free
    return np.stack([a1 * c * c + a2 * s_ * s_, a1 * s_ * s_ + a2 * c * c,
                     2 * c * s_ * (a1 - a2)], -1)


def has_free_strain(m: Lamina) -> bool:
    return m.eps1_free != 0.0 or m.eps2_free != 0.0


@dataclass
class CLTResult:
    eps0: np.ndarray  # mid-plane strains [ex, ey, gxy]
    kappa: np.ndarray  # curvatures [kx, ky, kxy] [1/mm]
    z_points: np.ndarray  # (n, 2) bottom/top z of every ply
    strain_global: np.ndarray  # (n, 2, 3)
    strain_local: np.ndarray  # (n, 2, 3)
    stress_local: np.ndarray  # (n, 2, 3) [MPa]
    stress_global: np.ndarray  # (n, 2, 3) [MPa]


def solve(lam: Laminate, N: Sequence[float], M: Sequence[float] = (0.0, 0.0, 0.0),
          abd: Optional[ABD] = None, residual: bool = False) -> CLTResult:
    """Solve the CLT equations for applied line loads N [N/mm], moments M [N]
    and, with ``residual``, the free hygrothermal ply strains of the
    (conditioned) material (False = purely mechanical).

    Returned strains are total strains; ply stresses are computed from the
    stress-producing strains eps - e_free, and the local strains
    ``strain_local`` are those stress-producing strains.
    """
    abd = abd_matrices(lam) if abd is None else abd
    load = np.concatenate([np.asarray(N, float), np.asarray(M, float)])
    residual = residual and has_free_strain(lam.material)
    if residual:
        N_r, M_r = residual_resultants(lam, abd)
        load = load + np.concatenate([N_r, M_r])
    defo = np.linalg.solve(abd.matrix, load)
    eps0, kappa = defo[:3], defo[3:]

    zp = np.stack([lam.z[:-1], lam.z[1:]], axis=1)  # (n,2)
    eps_g = eps0[None, None, :] + zp[..., None] * kappa[None, None, :]
    if residual:
        eps_g_mech = eps_g - free_strain_global(lam.material, lam.angles)[:, None, :]
    else:
        eps_g_mech = eps_g
    eps_l = global_to_local_strain(eps_g_mech, lam.angles[:, None])
    sig_l = np.einsum("kij,kpj->kpi", abd.Q, eps_l)
    sig_g = local_to_global_stress(sig_l, lam.angles[:, None])
    return CLTResult(eps0, kappa, zp, eps_g, eps_l, sig_l, sig_g)


@dataclass
class EffectiveProperties:
    Ex: float
    Ey: float
    Gxy: float
    nuxy: float
    Exf: float  # flexural modulus (x)
    Eyf: float  # flexural modulus (y)


def effective_properties(lam: Laminate, abd: Optional[ABD] = None) -> EffectiveProperties:
    """Apparent in-plane and flexural engineering constants of the laminate.

    Uses the blocks of the full inverse [[a, b], [b^T, d]] = ABD^-1, so the
    constants are correct for unsymmetric laminates (B != 0) too; for B = 0 this
    reduces to a = A^-1, d = D^-1.
    """
    abd = abd_matrices(lam) if abd is None else abd
    h = lam.thickness
    inv = np.linalg.inv(abd.matrix)
    a = inv[:3, :3]
    d = inv[3:, 3:]
    return EffectiveProperties(
        Ex=1.0 / (h * a[0, 0]),
        Ey=1.0 / (h * a[1, 1]),
        Gxy=1.0 / (h * a[2, 2]),
        nuxy=-a[0, 1] / a[0, 0],
        Exf=12.0 / (h ** 3 * d[0, 0]),
        Eyf=12.0 / (h ** 3 * d[1, 1]),
    )
