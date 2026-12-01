"""Numerical ground-truth laminate analysis (CLT + failure criteria).

``analyze_laminate`` is the single entry point that the dataset generator, the
validation scripts and the optimiser's verification step all use. It never
calls the surrogate model.

First-ply failure (FPF)
    Linear-elastic CLT -> ply strength ratios R_k for the selected criterion.
    FPF load factor (= safety factor) = min_k R_k, FPF load = R_min * |N|.

Progressive failure / last-ply failure (LPF)
    Ply-discount method with proportional load scaling: the load factor is
    raised to the next ply failure, failed plies are degraded and the
    laminate is re-analysed. Matrix-dominated failure degrades E2, G12, nu12;
    fibre failure degrades all ply moduli. The ultimate load factor is reached
    when every ply has failed in the fibre mode or when the degraded laminate
    can no longer carry the load (mid-plane strain above ``eps_collapse``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import clt, failure
from .failure import CRITERIA, FIBRE
from .laminate import Laminate

REF_PANEL = (500.0, 500.0)  # reference panel size [mm] for the displacement output


def corner_displacement(eps0: np.ndarray, Lx: float = REF_PANEL[0],
                        Ly: float = REF_PANEL[1]) -> float:
    """In-plane displacement magnitude [mm] of the far corner of an Lx x Ly panel
    under the uniform mid-plane strain field ``eps0`` (one corner fixed)."""
    ex, ey, gxy = eps0
    u = ex * Lx + 0.5 * gxy * Ly
    v = ey * Ly + 0.5 * gxy * Lx
    return float(np.hypot(u, v))


def ply_strength_ratios(lam: Laminate, res: clt.CLTResult, criterion: str):
    """Per-ply (min over bottom/top surface) FI, R and failure mode."""
    fr = failure.evaluate(criterion, res.stress_local, res.strain_local, lam.material)
    idx = np.argmin(fr.R, axis=1)  # critical surface of each ply
    rows = np.arange(lam.n_plies)
    return fr.fi[rows, idx], fr.R[rows, idx], fr.mode[rows, idx]


@dataclass
class ProgressiveResult:
    fpf_load_factor: float
    lpf_load_factor: float
    events: List[Dict] = field(default_factory=list)  # load factor, plies, mode

    @property
    def n_events(self) -> int:
        return len(self.events)


def progressive_failure(lam: Laminate, N: Sequence[float], M: Sequence[float] = (0, 0, 0),
                        criterion: str = "tsai_wu", degrade: float = 1e-3,
                        eps_collapse: float = 0.05, max_iter: int = 500) -> ProgressiveResult:
    m = lam.material
    n = lam.n_plies
    state = np.zeros(n, dtype=int)  # 0 intact, 1 matrix failed, 2 fibre failed
    load_factor = 0.0
    fpf = None
    events: List[Dict] = []

    for _ in range(max_iter):
        Q = np.empty((n, 3, 3))
        for k in range(n):
            if state[k] == 0:
                Q[k] = clt.reduced_stiffness(m)
            elif state[k] == 1:
                Q[k] = clt.reduced_stiffness(m, E2=m.E2 * degrade, G12=m.G12 * degrade,
                                             nu12=m.nu12 * degrade)
            else:
                Q[k] = clt.reduced_stiffness(m, E1=m.E1 * degrade, E2=m.E2 * degrade,
                                             G12=m.G12 * degrade, nu12=m.nu12 * degrade)
        abd = clt.abd_matrices(lam, Q)
        try:
            res = clt.solve(lam, N, M, abd)
        except np.linalg.LinAlgError:
            break
        if load_factor > 0 and np.max(np.abs(res.eps0)) * load_factor > eps_collapse:
            break  # stiffness collapse at the current load level

        _, R_int, mode_int = ply_strength_ratios(lam, res, criterion)
        s1 = res.stress_local[..., 0]
        R_fib = np.where(s1 >= 0, m.Xt / np.maximum(np.abs(s1), 1e-30),
                         m.Xc / np.maximum(np.abs(s1), 1e-30)).min(axis=1)
        R = np.where(state == 0, R_int, np.where(state == 1, R_fib, np.inf))
        mode = np.where(state == 0, mode_int, FIBRE)
        if not np.isfinite(R).any() or R.min() >= failure._RMAX:
            break
        R_min = float(R.min())
        if fpf is None:
            fpf = R_min
        load_factor = max(load_factor, R_min)
        failing = np.where(R <= R_min * (1 + 1e-9))[0]
        for k in failing:
            state[k] = 2 if (mode[k] == FIBRE or state[k] == 1) else 1
        events.append({"load_factor": load_factor, "plies": failing.tolist(),
                       "modes": ["fibre" if state[k] == 2 else "matrix" for k in failing]})
        if np.all(state == 2):
            break

    if fpf is None:  # unloaded laminate
        fpf = load_factor = float(failure._RMAX)
    return ProgressiveResult(float(fpf), float(load_factor), events)


def analyze_laminate(lam: Laminate, N: Sequence[float], M: Sequence[float] = (0, 0, 0),
                     criterion: str = "tsai_wu", progressive: bool = True,
                     abd: Optional[clt.ABD] = None) -> Dict:
    """Full numerical analysis of one laminate under one load case.

    Returns a dictionary with stiffness, response, ply-level stresses and the
    failure results of all four criteria (``criterion`` governs FPF/LPF).
    """
    abd = clt.abd_matrices(lam) if abd is None else abd
    res = clt.solve(lam, N, M, abd)
    eff = clt.effective_properties(lam, abd)
    N = np.asarray(N, float)
    N_mag = float(np.linalg.norm(N))

    out: Dict = {
        "A": abd.A, "B": abd.B, "D": abd.D,
        "Ex": eff.Ex, "Ey": eff.Ey, "Gxy": eff.Gxy, "nuxy": eff.nuxy,
        "Exf": eff.Exf, "Eyf": eff.Eyf,
        "eps0": res.eps0, "kappa": res.kappa,
        "max_abs_strain": float(np.max(np.abs(res.strain_global))),
        "max_displacement": corner_displacement(res.eps0),
        # ply-level (stress at the ply mid-surface = mean of bottom/top)
        "ply_stress_local": res.stress_local.mean(axis=1),
        "ply_stress_global": res.stress_global.mean(axis=1),
        "ply_strain_local": res.strain_local.mean(axis=1),
        "areal_mass": lam.areal_mass,
        "thickness": lam.thickness,
        "N_mag": N_mag,
    }
    for crit in CRITERIA:
        fi, R, mode = ply_strength_ratios(lam, res, crit)
        out[f"{crit}_ply_fi"] = fi
        out[f"{crit}_ply_R"] = R
        out[f"{crit}_fi_max"] = float(fi.max())
        out[f"{crit}_R_min"] = float(R.min())
        out[f"{crit}_critical_ply"] = int(np.argmin(R))
        out[f"{crit}_critical_mode"] = "fibre" if mode[np.argmin(R)] == FIBRE else "matrix"

    out["criterion"] = criterion
    out["fi_max"] = out[f"{criterion}_fi_max"]
    out["safety_factor"] = out[f"{criterion}_R_min"]
    out["fpf_load_factor"] = out["safety_factor"]
    out["fpf_load"] = out["safety_factor"] * N_mag
    out["critical_ply"] = out[f"{criterion}_critical_ply"]
    out["ply_R"] = out[f"{criterion}_ply_R"]
    out["ply_fi"] = out[f"{criterion}_ply_fi"]
    if progressive:
        pr = progressive_failure(lam, N, M, criterion)
        out["lpf_load_factor"] = pr.lpf_load_factor
        out["lpf_load"] = pr.lpf_load_factor * N_mag
        out["progressive_events"] = pr.events
    return out


def failure_index_sweep(lam: Laminate, N: Sequence[float], scales: np.ndarray,
                        criterion: str = "tsai_wu") -> np.ndarray:
    """Per-ply failure index for proportional load scaling, shape (len(scales), n)."""
    abd = clt.abd_matrices(lam)
    out = np.empty((len(scales), lam.n_plies))
    for i, s in enumerate(scales):
        res = clt.solve(lam, np.asarray(N) * s, abd=abd)
        out[i] = ply_strength_ratios(lam, res, criterion)[0]
    return out
