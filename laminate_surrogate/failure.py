"""Composite lamina failure criteria.

Every criterion returns, for ply stresses ``sig`` with shape (..., 3)
[sigma1, sigma2, tau12] in material axes:

* ``fi``    : the conventional failure index of the criterion at the applied
              load (failure when ``fi >= 1``):
                - Maximum stress / strain : max ratio (stress / allowable)
                - Tsai-Hill               : quadratic Hill expression
                - Tsai-Wu                 : full polynomial F_i s_i + F_ij s_i s_j
* ``R``     : strength ratio (load factor). Scaling the applied load by ``R``
              brings the ply exactly onto the failure surface. For the
              linear-elastic analysis used here first-ply failure load =
              min(R) * applied load.
* ``mode``  : 0 = fibre-dominated, 1 = matrix-dominated (transverse / shear),
              determined from the dominant maximum-stress ratio.

Strengths are positive magnitudes (Xc, Yc > 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .materials import Lamina

CRITERIA = ("max_stress", "max_strain", "tsai_hill", "tsai_wu", "hashin")
FIBRE, MATRIX = 0, 1
_EPS = 1e-30
_RMAX = 1e9  # strength ratio reported for (practically) unloaded plies


@dataclass
class FailureResult:
    fi: np.ndarray
    R: np.ndarray
    mode: np.ndarray


def _split(sig):
    sig = np.asarray(sig, dtype=float)
    return sig[..., 0], sig[..., 1], sig[..., 2]


def _stress_ratios(sig, m: Lamina):
    s1, s2, t = _split(sig)
    r1 = np.where(s1 >= 0, s1 / m.Xt, -s1 / m.Xc)
    r2 = np.where(s2 >= 0, s2 / m.Yt, -s2 / m.Yc)
    r6 = np.abs(t) / m.S
    return r1, r2, r6


def failure_mode(sig, m: Lamina) -> np.ndarray:
    r1, r2, r6 = _stress_ratios(sig, m)
    return np.where(r1 >= np.maximum(r2, r6), FIBRE, MATRIX).astype(int)


def _ratio_from_fi(fi: np.ndarray, power: float = 1.0) -> np.ndarray:
    with np.errstate(divide="ignore"):
        R = np.where(fi > _EPS, fi ** (-1.0 / power), _RMAX)
    return np.minimum(R, _RMAX)


def max_stress(sig, m: Lamina) -> FailureResult:
    r1, r2, r6 = _stress_ratios(sig, m)
    fi = np.maximum(np.maximum(r1, r2), r6)
    mode = np.where(r1 >= np.maximum(r2, r6), FIBRE, MATRIX).astype(int)
    return FailureResult(fi, _ratio_from_fi(fi), mode)


def max_strain(eps, m: Lamina) -> FailureResult:
    """Maximum strain criterion. ``eps`` = local strains [e1, e2, g12]."""
    a = m.strain_allowables
    e1, e2, g = _split(eps)
    r1 = np.where(e1 >= 0, e1 / a["e1t"], -e1 / a["e1c"])
    r2 = np.where(e2 >= 0, e2 / a["e2t"], -e2 / a["e2c"])
    r6 = np.abs(g) / a["g12"]
    fi = np.maximum(np.maximum(r1, r2), r6)
    mode = np.where(r1 >= np.maximum(r2, r6), FIBRE, MATRIX).astype(int)
    return FailureResult(fi, _ratio_from_fi(fi), mode)


def tsai_hill(sig, m: Lamina) -> FailureResult:
    s1, s2, t = _split(sig)
    X = np.where(s1 >= 0, m.Xt, m.Xc)
    Y = np.where(s2 >= 0, m.Yt, m.Yc)
    fi = (s1 / X) ** 2 - s1 * s2 / X ** 2 + (s2 / Y) ** 2 + (t / m.S) ** 2
    fi = np.maximum(fi, 0.0)
    return FailureResult(fi, _ratio_from_fi(fi, power=2.0), failure_mode(sig, m))


def tsai_wu_coefficients(m: Lamina) -> Dict[str, float]:
    F1 = 1.0 / m.Xt - 1.0 / m.Xc
    F2 = 1.0 / m.Yt - 1.0 / m.Yc
    F11 = 1.0 / (m.Xt * m.Xc)
    F22 = 1.0 / (m.Yt * m.Yc)
    F66 = 1.0 / m.S ** 2
    F12 = -0.5 * np.sqrt(F11 * F22)  # Tsai-Hahn interaction estimate
    return dict(F1=F1, F2=F2, F11=F11, F22=F22, F66=F66, F12=F12)


def tsai_wu(sig, m: Lamina) -> FailureResult:
    s1, s2, t = _split(sig)
    c = tsai_wu_coefficients(m)
    a = c["F11"] * s1 ** 2 + c["F22"] * s2 ** 2 + c["F66"] * t ** 2 + 2 * c["F12"] * s1 * s2
    b = c["F1"] * s1 + c["F2"] * s2
    fi = a + b
    # a R^2 + b R - 1 = 0 -> positive root (a > 0 for F12^2 < F11 F22)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(a > _EPS, (-b + np.sqrt(b * b + 4 * a)) / (2 * a),
                     np.where(b > _EPS, 1.0 / np.maximum(b, _EPS), _RMAX))
    R = np.minimum(R, _RMAX)
    return FailureResult(fi, R, failure_mode(sig, m))


def hashin(sig, m: Lamina) -> FailureResult:
    """Hashin (1980) plane-stress criterion, mode-separated.

    fibre tension     (s1 >= 0): (s1/Xt)^2 + (t12/S)^2
    fibre compression (s1 <  0): (s1/Xc)^2
    matrix tension    (s2 >= 0): (s2/Yt)^2 + (t12/S)^2
    matrix compression(s2 <  0): (s2/2S_T)^2 + [(Yc/2S_T)^2 - 1] s2/Yc + (t12/S)^2
    with S_T = Yc / (2 tan 53°). ``fi`` is the largest active mode index and
    ``mode`` is fibre or matrix accordingly.
    """
    s1, s2, t = _split(sig)
    ST = m.S_T
    f_fib = np.where(s1 >= 0, (s1 / m.Xt) ** 2 + (t / m.S) ** 2, (s1 / m.Xc) ** 2)
    f_mat = np.where(s2 >= 0, (s2 / m.Yt) ** 2 + (t / m.S) ** 2,
                     (s2 / (2 * ST)) ** 2 + ((m.Yc / (2 * ST)) ** 2 - 1) * s2 / m.Yc
                     + (t / m.S) ** 2)
    fi = np.maximum(f_fib, f_mat)
    mode = np.where(f_fib > f_mat, FIBRE, MATRIX).astype(int)  # tie (pure shear) -> matrix
    # proportional loading from zero: every active mode is a quadratic in R
    a_f = np.where(s1 >= 0, (s1 / m.Xt) ** 2 + (t / m.S) ** 2, (s1 / m.Xc) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        R_f = np.where(a_f > _EPS, 1 / np.sqrt(a_f), _RMAX)
        a_m = np.where(s2 >= 0, (s2 / m.Yt) ** 2 + (t / m.S) ** 2,
                       (s2 / (2 * ST)) ** 2 + (t / m.S) ** 2)
        b_m = np.where(s2 >= 0, 0.0, ((m.Yc / (2 * ST)) ** 2 - 1) * s2 / m.Yc)
        sq = np.sqrt(b_m * b_m + 4 * a_m)
        R_m = np.where(a_m > _EPS, np.where(b_m >= 0, 2 / (b_m + sq), (sq - b_m) / (2 * a_m)),
                       np.where(b_m > _EPS, 1 / np.maximum(b_m, _EPS), _RMAX))
    R = np.minimum(np.minimum(R_f, R_m), _RMAX)
    return FailureResult(fi, R, mode)


def failure_index(criterion: str, sig, m: Lamina, S=None) -> np.ndarray:
    """Failure index only (fast path used inside the strength-ratio search)."""
    if criterion == "hashin":
        s1, s2, t = sig[..., 0], sig[..., 1], sig[..., 2]
        tt = (t / m.S) ** 2
        ST2 = 2.0 * m.S_T
        f_fib = np.where(s1 >= 0, (s1 / m.Xt) ** 2 + tt, (s1 / m.Xc) ** 2)
        f_mat = np.where(s2 >= 0, (s2 / m.Yt) ** 2 + tt,
                         (s2 / ST2) ** 2 + ((m.Yc / ST2) ** 2 - 1) * s2 / m.Yc + tt)
        return np.maximum(f_fib, f_mat)
    if criterion == "tsai_wu":
        c = tsai_wu_coefficients(m)
        s1, s2, t = sig[..., 0], sig[..., 1], sig[..., 2]
        return (c["F11"] * s1 ** 2 + c["F22"] * s2 ** 2 + c["F66"] * t ** 2
                + 2 * c["F12"] * s1 * s2 + c["F1"] * s1 + c["F2"] * s2)
    S = _compliance(m) if S is None else S
    return evaluate(criterion, sig, sig @ S.T, m).fi


def _compliance(m: Lamina) -> np.ndarray:
    return np.array([[1 / m.E1, -m.nu12 / m.E1, 0], [-m.nu12 / m.E1, 1 / m.E2, 0],
                     [0, 0, 1 / m.G12]])


def strength_ratio(criterion: str, m: Lamina, sig_mech, sig_res=None,
                   n_grid: int = 28, n_bisect: int = 32) -> FailureResult:
    """Strength ratio with residual stresses: smallest R >= 0 such that
    FI(sig_res + R * sig_mech) = 1 (only the mechanical load is scaled).

    ``fi`` is evaluated at R = 1 (the applied load plus the residual stress)
    and ``mode`` at the failure point. Without residual stresses this returns
    the closed-form result of :func:`evaluate`. If the residual stress alone
    already violates the criterion, R = 0.
    """
    sig_mech = np.asarray(sig_mech, float)
    S = _compliance(m)
    if sig_res is None or not np.any(sig_res):
        return evaluate(criterion, sig_mech, sig_mech @ S.T, m)
    sig_res = np.broadcast_to(np.asarray(sig_res, float), sig_mech.shape)

    def fi_of(sig):
        return failure_index(criterion, sig, m, S)

    lam = np.geomspace(1e-4, 1e6, n_grid)
    trial = sig_res[..., None, :] + lam[:, None] * sig_mech[..., None, :]
    f = fi_of(trial)  # (..., G)
    f0 = fi_of(sig_res)
    above = f >= 1.0
    has = above.any(-1)
    first = np.argmax(above, axis=-1)
    hi = np.where(has, lam[first], _RMAX)
    lo = np.where(first > 0, lam[np.maximum(first - 1, 0)], 0.0)
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        fm = fi_of(sig_res + mid[..., None] * sig_mech)
        up = fm >= 1.0
        hi = np.where(has & up, mid, hi)
        lo = np.where(has & ~up, mid, lo)
    R = np.where(f0 >= 1.0, 0.0, np.where(has, hi, _RMAX))
    fail_sig = sig_res + np.minimum(R, 1e3)[..., None] * sig_mech
    mode = evaluate(criterion, fail_sig, fail_sig @ S.T, m).mode
    sig_applied = sig_res + sig_mech
    fi = fi_of(sig_applied)
    return FailureResult(fi, np.minimum(R, _RMAX), mode)


def fibre_strength_ratio(m: Lamina, s1_mech, s1_res=None):
    """Fibre-only (max stress on sigma1) ratio, used for matrix-cracked plies."""
    s1_mech = np.asarray(s1_mech, float)
    s1_res = np.zeros_like(s1_mech) if s1_res is None else np.asarray(s1_res, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(s1_mech > 0, (m.Xt - s1_res) / s1_mech,
                     np.where(s1_mech < 0, (-m.Xc - s1_res) / s1_mech, _RMAX))
    return np.clip(R, 0.0, _RMAX)


def evaluate(criterion: str, stress_local, strain_local, m: Lamina) -> FailureResult:
    if criterion == "max_stress":
        return max_stress(stress_local, m)
    if criterion == "max_strain":
        return max_strain(strain_local, m)
    if criterion == "tsai_hill":
        return tsai_hill(stress_local, m)
    if criterion == "tsai_wu":
        return tsai_wu(stress_local, m)
    if criterion == "hashin":
        return hashin(stress_local, m)
    raise ValueError(f"Unknown criterion '{criterion}'. Choose from {CRITERIA}")


def failure_envelope(m: Lamina, criterion: str, n: int = 361):
    """Failure envelope in the (sigma1, sigma2) plane (tau12 = 0).

    Returns arrays (s1, s2) on the envelope obtained by radial load scaling.
    For ``max_strain`` the local strains follow from the lamina compliance.
    """
    phi = np.linspace(0, 2 * np.pi, n)
    sig = np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], -1)
    compliance = np.array([[1 / m.E1, -m.nu12 / m.E1, 0],
                           [-m.nu12 / m.E1, 1 / m.E2, 0],
                           [0, 0, 1 / m.G12]])
    eps = sig @ compliance.T
    R = evaluate(criterion, sig, eps, m).R
    return sig[:, 0] * R, sig[:, 1] * R
