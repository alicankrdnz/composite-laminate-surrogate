"""Linear buckling of a simply supported rectangular laminated plate.

Rayleigh-Ritz with the sine series w = sum W_mn sin(m pi x / a) sin(n pi y / b)
(m, n = 1..M), which satisfies w = 0 on all edges of a simply supported plate.

    strain energy  U = 1/2 ∫ k^T D k dA,          k = (w,xx, w,yy, 2 w,xy)
    load potential V = 1/2 ∫ Nx w,x² + Ny w,y² + 2 Nxy w,x w,y dA

Buckling under the load factor lam (applied in-plane loads N scaled by lam):
K W = -lam G(N) W. The full bending stiffness including the D16/D26
bend-twist coupling is used; for unsymmetric laminates the reduced stiffness
D* = D - B A^-1 B is used (in-plane stretching treated as unconstrained).
Integrals are evaluated with Gauss-Legendre quadrature.

The critical load factor is lam_cr = 1 / max(mu) with mu the eigenvalues of
-G W = mu K W; if no mu > 0 (pure tension) the plate does not buckle and
``np.inf`` is returned.

Checks (tests/test_physics.py): isotropic square plate, uniaxial compression
N_cr = 4 pi² D / b²; specially orthotropic Navier solution; shear buckling
coefficient of the square isotropic plate (k_s ≈ 9.34).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence, Tuple

import numpy as np
from scipy.linalg import eigh


@lru_cache(maxsize=8)
def _ritz_matrices(a: float, b: float, n_terms: int, n_gauss: int):
    """Stiffness basis matrices (for D11, D12, D22, D66, D16, D26) and load
    matrices (for Nx, Ny, Nxy) of the sine basis on an a x b plate."""
    xg, wg = np.polynomial.legendre.leggauss(n_gauss)
    x = 0.5 * a * (xg + 1)
    y = 0.5 * b * (xg + 1)
    wx, wy = 0.5 * a * wg, 0.5 * b * wg
    m = np.arange(1, n_terms + 1)
    am, bn = m * np.pi / a, m * np.pi / b
    sx, cx = np.sin(np.outer(x, am)), np.cos(np.outer(x, am))  # (Q, M)
    sy, cy = np.sin(np.outer(y, bn)), np.cos(np.outer(y, bn))
    # basis index k = (i, j): phi = sin(am_i x) sin(bn_j y); arrays (Qx, Qy, M*M)
    def outer(fx, fy):
        return np.einsum("pi,qj->pqij", fx, fy).reshape(len(x), len(y), -1)
    wxx = outer(-sx * am ** 2, sy)
    wyy = outer(sx, -sy * bn ** 2)
    wxy = outer(cx * am, cy * bn)
    w_x = outer(cx * am, sy)
    w_y = outer(sx, cy * bn)
    W = np.outer(wx, wy)[..., None, None]

    def integ(f, g):
        return (W * f[..., :, None] * g[..., None, :]).sum((0, 1))

    K = {
        "D11": integ(wxx, wxx), "D22": integ(wyy, wyy),
        "D12": integ(wxx, wyy) + integ(wyy, wxx),
        "D66": 4 * integ(wxy, wxy),
        "D16": 2 * (integ(wxx, wxy) + integ(wxy, wxx)),
        "D26": 2 * (integ(wyy, wxy) + integ(wxy, wyy)),
    }
    G = {"Nx": integ(w_x, w_x), "Ny": integ(w_y, w_y),
         "Nxy": integ(w_x, w_y) + integ(w_y, w_x)}
    return K, G


def reduced_bending_stiffness(A: np.ndarray, B: np.ndarray, D: np.ndarray) -> np.ndarray:
    """D* = D - B A^-1 B (equals D for symmetric laminates)."""
    if not np.any(B):
        return D
    return D - B @ np.linalg.solve(A, B)


def buckling_load_factor(D: np.ndarray, N: Sequence[float], a: float = 200.0,
                         b: float = 200.0, n_terms: int = 7, n_gauss: int = 24) -> float:
    """Critical load factor lam_cr of the in-plane load ``N`` [N/mm] for a simply
    supported a x b plate with bending stiffness ``D`` [N mm] (np.inf if the
    load cannot cause buckling)."""
    Kb, Gb = _ritz_matrices(float(a), float(b), int(n_terms), int(n_gauss))
    K = (D[0, 0] * Kb["D11"] + D[0, 1] * Kb["D12"] + D[1, 1] * Kb["D22"]
         + D[2, 2] * Kb["D66"] + D[0, 2] * Kb["D16"] + D[1, 2] * Kb["D26"])
    Nx, Ny, Nxy = (float(v) for v in N)
    G = Nx * Gb["Nx"] + Ny * Gb["Ny"] + Nxy * Gb["Nxy"]
    mu = eigh(-G, K, eigvals_only=True)
    mu_max = float(mu.max())
    if mu_max <= 1e-12 * max(1.0, np.abs(mu).max()):
        return np.inf
    return 1.0 / mu_max


def buckling_load(lam_cr: float, N: Sequence[float], cap: float = 1e6) -> Tuple[float, float]:
    """(buckling load |N|·lam_cr [N/mm] capped at ``cap``, capped load factor)."""
    N_mag = float(np.linalg.norm(N))
    load = min(lam_cr * N_mag, cap) if np.isfinite(lam_cr) else cap
    return load, load / max(N_mag, 1e-12)
