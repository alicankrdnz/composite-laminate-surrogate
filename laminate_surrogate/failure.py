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

CRITERIA = ("max_stress", "max_strain", "tsai_hill", "tsai_wu")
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


def evaluate(criterion: str, stress_local, strain_local, m: Lamina) -> FailureResult:
    if criterion == "max_stress":
        return max_stress(stress_local, m)
    if criterion == "max_strain":
        return max_strain(strain_local, m)
    if criterion == "tsai_hill":
        return tsai_hill(stress_local, m)
    if criterion == "tsai_wu":
        return tsai_wu(stress_local, m)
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
