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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import buckling, clt, failure
from .failure import CRITERIA, FIBRE
from .laminate import Laminate

REF_PANEL = (500.0, 500.0)  # reference panel size [mm] for the displacement output
BUCKLING_PANEL = (200.0, 200.0)  # simply supported buckling panel a x b [mm]


def corner_displacement(eps0: np.ndarray, Lx: float = REF_PANEL[0],
                        Ly: float = REF_PANEL[1]) -> float:
    """Maximum in-plane relative displacement [mm] between opposite corners of an
    Lx x Ly reference panel under the uniform mid-plane strain field ``eps0``.

    With u = ex x + ½gxy y, v = ½gxy x + ey y, the two diagonals give
    d1 = (ex Lx + ½gxy Ly, ½gxy Lx + ey Ly) and d2 = (ex Lx − ½gxy Ly, ½gxy Lx − ey Ly)
    (corner (Lx, 0) relative to (0, Ly)). Taking the larger of |d1| and |d2|
    makes the result independent of the panel corner chosen and of the sign
    of the shear strain (gxy -> −gxy swaps the two diagonals).
    """
    ex, ey, gxy = eps0
    d1 = np.hypot(ex * Lx + 0.5 * gxy * Ly, 0.5 * gxy * Lx + ey * Ly)
    d2 = np.hypot(ex * Lx - 0.5 * gxy * Ly, 0.5 * gxy * Lx - ey * Ly)
    return float(max(d1, d2))


def ply_strength_ratios(lam: Laminate, res: clt.CLTResult, criterion: str,
                        res_th: Optional[clt.CLTResult] = None):
    """Per-ply (critical of bottom/top surface) FI, R and failure mode.

    ``res`` is the mechanical solution for the applied load; ``res_th`` the
    thermal residual solution (None = no residual stress). R scales only the
    mechanical load: FI(sig_res + R sig_mech) = 1.
    """
    sig_res = None if res_th is None else res_th.stress_local
    fr = failure.strength_ratio(criterion, lam.material, res.stress_local, sig_res)
    idx = np.argmin(fr.R, axis=1)  # critical surface of each ply
    rows = np.arange(lam.n_plies)
    return fr.fi[rows, idx], fr.R[rows, idx], fr.mode[rows, idx]


@dataclass
class ProgressiveResult:
    fpf_load_factor: float
    lpf_load_factor: float
    events: List[Dict] = field(default_factory=list)  # load factor, plies, mode
    max_strain: float = 0.0  # largest mid-plane strain at any accepted load level
    ended_by: str = ""  # all_fibre | collapse | singular | unloaded | max_iter

    @property
    def n_events(self) -> int:
        return len(self.events)


def _collapse_factor(eps_t: np.ndarray, eps_m: np.ndarray, eps_collapse: float) -> float:
    """Smallest load factor at which |eps_t + lam eps_m| reaches eps_collapse."""
    lam = np.inf
    for et, em in zip(eps_t, eps_m):
        if em > 0:
            lam = min(lam, (eps_collapse - et) / em)
        elif em < 0:
            lam = min(lam, (-eps_collapse - et) / em)
    return max(lam, 0.0)


def _ply_stiffness(m, state: np.ndarray, degrade: float) -> np.ndarray:
    Q = np.empty((state.size, 3, 3))
    for k, s in enumerate(state):
        if s == 0:
            Q[k] = clt.reduced_stiffness(m)
        elif s == 1:
            Q[k] = clt.reduced_stiffness(m, E2=m.E2 * degrade, G12=m.G12 * degrade,
                                         nu12=m.nu12 * degrade)
        else:
            Q[k] = clt.reduced_stiffness(m, E1=m.E1 * degrade, E2=m.E2 * degrade,
                                         G12=m.G12 * degrade, nu12=m.nu12 * degrade)
    return Q


def progressive_failure(lam: Laminate, N: Sequence[float], M: Sequence[float] = (0, 0, 0),
                        criterion: str = "hashin", degrade: float = 1e-3,
                        eps_collapse: float = 0.05, max_iter: int = 500,
                        thermal: bool = True) -> ProgressiveResult:
    """Ply-discount progressive failure under proportional mechanical loading.

    With ``thermal`` the cure residual stresses are included and recomputed
    after every degradation. Before a new load level is accepted, the total
    mid-plane strain at that level is checked: if it would exceed
    ``eps_collapse`` the laminate fails by excessive deformation at the load
    factor where the limit is reached (no accepted state ever exceeds it).
    """
    m = lam.material
    n = lam.n_plies
    dT = m.dT_cure if thermal else 0.0
    state = np.zeros(n, dtype=int)  # 0 intact, 1 matrix failed, 2 fibre failed
    load_factor = 0.0
    fpf = None
    events: List[Dict] = []
    max_strain = 0.0
    ended_by = "max_iter"

    for _ in range(max_iter):
        abd = clt.abd_matrices(lam, _ply_stiffness(m, state, degrade))
        try:
            res = clt.solve(lam, N, M, abd)
            res_t = clt.solve(lam, (0, 0, 0), (0, 0, 0), abd, dT) if dT else None
        except np.linalg.LinAlgError:
            ended_by = "singular"
            break
        eps_t = res_t.eps0 if res_t is not None else np.zeros(3)
        lam_collapse = _collapse_factor(eps_t, res.eps0, eps_collapse)
        if load_factor > 0 and load_factor >= lam_collapse:
            ended_by = "collapse"  # degraded laminate cannot hold the current load
            break

        _, R_int, mode_int = ply_strength_ratios(lam, res, criterion, res_t)
        s1_res = None if res_t is None else res_t.stress_local[..., 0]
        R_fib = failure.fibre_strength_ratio(m, res.stress_local[..., 0], s1_res).min(axis=1)
        R = np.where(state == 0, R_int, np.where(state == 1, R_fib, np.inf))
        mode = np.where(state == 0, mode_int, FIBRE)
        if not np.isfinite(R).any() or R.min() >= failure._RMAX:
            break
        R_min = float(R.min())
        if fpf is None:
            fpf = R_min
        elif max(load_factor, R_min) > lam_collapse:
            # the strain limit is reached before the next ply fails: ultimate
            # failure by excessive deformation at lam_collapse
            load_factor = max(load_factor, lam_collapse)
            max_strain = max(max_strain, float(np.max(np.abs(eps_t + load_factor * res.eps0))))
            ended_by = "collapse"
            break
        load_factor = max(load_factor, R_min)
        max_strain = max(max_strain, float(np.max(np.abs(eps_t + load_factor * res.eps0))))
        failing = np.where(R <= R_min * (1 + 1e-9))[0]
        for k in failing:
            state[k] = 2 if (mode[k] == FIBRE or state[k] == 1) else 1
        events.append({"load_factor": load_factor, "plies": failing.tolist(),
                       "modes": ["fibre" if state[k] == 2 else "matrix" for k in failing]})
        if np.all(state == 2):
            ended_by = "all_fibre"
            break

    if fpf is None:  # unloaded laminate
        fpf = load_factor = float(failure._RMAX)
        ended_by = "unloaded"
    return ProgressiveResult(float(fpf), float(load_factor), events, max_strain, ended_by)


def analyze_laminate(lam: Laminate, N: Sequence[float], M: Sequence[float] = (0, 0, 0),
                     criterion: str = "hashin", progressive: bool = True,
                     abd: Optional[clt.ABD] = None, thermal: bool = True,
                     buckling_panel: Optional[Tuple[float, float]] = BUCKLING_PANEL,
                     all_criteria: bool = True) -> Dict:
    """Full numerical analysis of one laminate (specimen) under one load case.

    * Mechanical response to ``N``, ``M`` (CLT, B != 0 allowed).
    * Cure residual stresses (``thermal``, dT = material.dT_cure), included in
      every failure evaluation; the load factor scales the mechanical load only.
    * Ply failure: all criteria in :data:`failure.CRITERIA`; ``criterion``
      governs FPF, safety factor, critical ply and progressive LPF.
    * Linear buckling of a simply supported ``buckling_panel`` (a x b) plate
      (Rayleigh-Ritz, D* = D - B A^-1 B); structural safety factor
      = min(material FPF factor, buckling factor).

    Displacement and strain outputs are the mechanical (load-induced) parts;
    ply stresses are total (residual + mechanical).
    """
    abd = clt.abd_matrices(lam) if abd is None else abd
    dT = lam.material.dT_cure if thermal else 0.0
    res = clt.solve(lam, N, M, abd)
    res_t = clt.solve(lam, (0, 0, 0), (0, 0, 0), abd, dT) if dT else None
    eff = clt.effective_properties(lam, abd)
    N = np.asarray(N, float)
    N_mag = float(np.linalg.norm(N))
    sig_tot = res.stress_local + (res_t.stress_local if res_t is not None else 0.0)
    sig_tot_g = res.stress_global + (res_t.stress_global if res_t is not None else 0.0)

    out: Dict = {
        "A": abd.A, "B": abd.B, "D": abd.D,
        "Ex": eff.Ex, "Ey": eff.Ey, "Gxy": eff.Gxy, "nuxy": eff.nuxy,
        "Exf": eff.Exf, "Eyf": eff.Eyf,
        "eps0": res.eps0, "kappa": res.kappa,
        "thermal_eps0": None if res_t is None else res_t.eps0,
        "thermal_kappa": None if res_t is None else res_t.kappa,
        "max_abs_strain": float(np.max(np.abs(res.strain_global))),
        "max_displacement": corner_displacement(res.eps0),
        # ply-level (stress at the ply mid-surface = mean of bottom/top)
        "ply_stress_local": sig_tot.mean(axis=1),
        "ply_stress_global": sig_tot_g.mean(axis=1),
        "ply_stress_residual": (np.zeros((lam.n_plies, 3)) if res_t is None
                                else res_t.stress_local.mean(axis=1)),
        "ply_strain_local": res.strain_local.mean(axis=1),
        "areal_mass": lam.areal_mass,
        "thickness": lam.thickness,
        "N_mag": N_mag,
    }
    for crit in (CRITERIA if all_criteria else (criterion,)):
        fi, R, mode = ply_strength_ratios(lam, res, crit, res_t)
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

    if buckling_panel is not None:
        Dstar = buckling.reduced_bending_stiffness(abd.A, abd.B, abd.D)
        lam_b = buckling.buckling_load_factor(Dstar, N, *buckling_panel)
        b_load, b_factor = buckling.buckling_load(lam_b, N)
        out["buckling_load_factor"] = b_factor
        out["buckling_load"] = b_load
        out["structural_sf"] = min(out["safety_factor"], b_factor)
        out["governing_mode"] = "buckling" if b_factor < out["safety_factor"] else "material"

    if progressive:
        pr = progressive_failure(lam, N, M, criterion, thermal=thermal)
        out["lpf_load_factor"] = pr.lpf_load_factor
        out["lpf_load"] = pr.lpf_load_factor * N_mag
        out["lpf_max_strain"] = pr.max_strain
        out["progressive_events"] = pr.events
    return out


def failure_index_sweep(lam: Laminate, N: Sequence[float], scales: np.ndarray,
                        criterion: str = "hashin", thermal: bool = True) -> np.ndarray:
    """Per-ply failure index for proportional mechanical load scaling (residual
    stresses held constant), shape (len(scales), n)."""
    abd = clt.abd_matrices(lam)
    dT = lam.material.dT_cure if thermal else 0.0
    res_t = clt.solve(lam, (0, 0, 0), (0, 0, 0), abd, dT) if dT else None
    m = lam.material
    S = failure._compliance(m)
    out = np.empty((len(scales), lam.n_plies))
    for i, s in enumerate(scales):
        res = clt.solve(lam, np.asarray(N) * s, abd=abd)
        sig = res.stress_local + (res_t.stress_local if res_t is not None else 0.0)
        fi = failure.evaluate(criterion, sig, sig @ S.T, m).fi
        out[i] = fi.max(axis=1)
    return out
