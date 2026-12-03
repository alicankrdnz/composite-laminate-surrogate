"""Numerical ground-truth laminate analysis (CLT + failure criteria).

``analyze_laminate`` is the single entry point that the dataset generator, the
validation scripts and the optimiser's verification step all use. It never
calls the surrogate model.

First-ply failure (FPF)
    Linear-elastic CLT -> ply strength ratios R_k for the selected criterion.
    FPF load factor (= safety factor) = min_k R_k, FPF load = R_min * |N|.

Hygrothermal environment
    The ply material is conditioned to the service environment
    (materials.at_environment: Chamis matrix degradation, free hygrothermal
    strains from the cure temperature and absorbed moisture). Plies whose
    matrix already fails under the residual stresses alone are transversely
    cracked before any load is applied: first-ply failure has then already
    occurred, so the FPF load and the material safety factor are 0 (such
    specimens are rejected from the datasets). The cracked plies are
    discounted for the stiffness, LPF and buckling outputs, which are still
    reported.

Free-edge delamination
    Closed-form onset estimate after Kim & Soni (J. Compos. Mater. 1984/1988):
    at every interface the sublaminate above it carries, near a traction-free
    edge, the resultant of its ply-stress mismatch (ply stress minus laminate
    average). Equilibrium of the edge boundary layer gives interlaminar shear
    forces F_n, F_t and the peeling moment M_z; with an exponential boundary
    layer of decay length lambda = BOUNDARY_LAYER * h (calibrated on O'Brien's
    laminate A) the stresses averaged over b0 = one ply thickness are
        sigma_z = M_z e^(-b0/lambda) / lambda^2,  tau = F (1 - e^(-b0/lambda)) / b0,
    and onset follows the quadratic criterion
        (<sigma_z>/Zt)^2 + (tau_nz/S13)^2 + (tau_tz/S13)^2 = 1
    with residual (constant) + mechanical (scaled) parts. A free edge parallel
    to each principal in-plane load is checked (see free_edge_delamination).

Post-buckling capacity
    Effective-width estimate (von Karman / Marguerre): above the buckling load
    the panel edges carry the extra load, the ultimate load factor being
        lambda_pb = sqrt(lambda_cr * lambda_mat)   if lambda_cr < lambda_mat,
    lambda_mat otherwise. collapse_sf = min(lambda_pb, lambda_delam) is the
    safety factor when buckling is allowed below ultimate load;
    structural_sf = min(material, buckling, delamination) when it is not.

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
from .failure import CRITERIA, FIBRE, MATRIX
from .laminate import Laminate
from .materials import Environment, at_environment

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
                        res_th: Optional[clt.CLTResult] = None,
                        cracked: Optional[np.ndarray] = None):
    """Per-ply (critical of bottom/top surface) FI, R and failure mode.

    ``res`` is the mechanical solution for the applied load; ``res_th`` the
    residual (hygrothermal) solution (None = no residual stress). R scales
    only the mechanical load: FI(sig_res + R sig_mech) = 1. Plies flagged in
    ``cracked`` (matrix already failed) are checked for fibre failure only.
    """
    sig_res = None if res_th is None else res_th.stress_local
    fr = failure.strength_ratio(criterion, lam.material, res.stress_local, sig_res)
    idx = np.argmin(fr.R, axis=1)  # critical surface of each ply
    rows = np.arange(lam.n_plies)
    fi, R, mode = fr.fi[rows, idx], fr.R[rows, idx], fr.mode[rows, idx]
    if cracked is not None and np.any(cracked):
        s1_res = None if sig_res is None else sig_res[..., 0]
        R_f = failure.fibre_strength_ratio(lam.material, res.stress_local[..., 0], s1_res).min(1)
        R = np.where(cracked, R_f, R)
        fi = np.where(cracked, 1.0 / np.maximum(R_f, 1e-12), fi)
        mode = np.where(cracked, FIBRE, mode)
    return fi, R, mode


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
                        thermal: bool = True,
                        init_state: Optional[np.ndarray] = None) -> ProgressiveResult:
    """Ply-discount progressive failure under proportional mechanical loading.

    ``lam`` must carry the conditioned material (materials.at_environment).
    With ``thermal`` the hygrothermal residual stresses are included and
    recomputed after every degradation; ``init_state`` marks plies already
    cracked by them. Before a new load level is accepted, the total mid-plane
    strain at that level is checked: if it would exceed ``eps_collapse`` the
    laminate fails by excessive deformation at the load factor where the
    limit is reached (no accepted state ever exceeds it).
    """
    m = lam.material
    n = lam.n_plies
    residual = thermal and clt.has_free_strain(m)
    state = (np.zeros(n, dtype=int) if init_state is None
             else np.asarray(init_state, int).copy())  # 0 intact, 1 matrix, 2 fibre failed
    load_factor = 0.0
    fpf = None
    events: List[Dict] = []
    max_strain = 0.0
    ended_by = "max_iter"

    for _ in range(max_iter):
        abd = clt.abd_matrices(lam, _ply_stiffness(m, state, degrade))
        try:
            res = clt.solve(lam, N, M, abd)
            res_t = clt.solve(lam, (0, 0, 0), (0, 0, 0), abd, residual=True) if residual else None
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
        if fpf is None and R_min > lam_collapse:
            # laminate pre-cracked by residual stresses deforms beyond the strain
            # limit before any further ply fails: collapse is the first failure
            fpf = load_factor = lam_collapse
            max_strain = max(max_strain, float(np.max(np.abs(eps_t + load_factor * res.eps0))))
            ended_by = "collapse"
            break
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


def condition(lam: Laminate, env: Optional[Environment] = None,
              thermal: bool = True) -> Laminate:
    """``lam`` with its material conditioned to ``env`` (no residual strain if
    not ``thermal``)."""
    m = at_environment(lam.material, env)
    if not thermal:
        from dataclasses import replace
        m = replace(m, eps1_free=0.0, eps2_free=0.0)
    return Laminate(lam.angles, m, lam.thicknesses, name=lam.name)


def residual_cracking(lam: Laminate, criterion: str = "hashin", degrade: float = 1e-3,
                      max_iter: int = 50) -> np.ndarray:
    """Ply state (0 intact, 1 matrix cracked) after the hygrothermal residual
    stresses alone: plies whose matrix fails without load are discounted and
    the residual field is recomputed until no further ply cracks."""
    state = np.zeros(lam.n_plies, dtype=int)
    if not clt.has_free_strain(lam.material):
        return state
    m = lam.material
    S = failure._compliance(m)
    for _ in range(max_iter):
        abd = clt.abd_matrices(lam, _ply_stiffness(m, state, degrade))
        sig = clt.solve(lam, (0, 0, 0), (0, 0, 0), abd, residual=True).stress_local
        ev = failure.evaluate(criterion, sig, sig @ S.T, m)
        new = (ev.fi.max(axis=1) >= 1.0) & (state == 0)
        if not new.any():
            break
        state[new] = 1
    return state


def _smallest_root(a: np.ndarray, b: np.ndarray, s: np.ndarray, iz: int) -> float:
    """Smallest lambda >= 0 with sum_i ((a_i + lambda b_i)/s_i)^2 = 1, where the
    component ``iz`` (interlaminar normal stress) only counts when tensile."""
    best = np.inf
    for with_z in (True, False):
        w = np.ones_like(a)
        if not with_z:
            w[iz] = 0.0
        A = np.sum(w * (b / s) ** 2)
        B = 2 * np.sum(w * a * b / s ** 2)
        C = np.sum(w * (a / s) ** 2) - 1.0
        if C >= 0:  # already critical without mechanical load
            if (a[iz] > 0) == with_z or a[iz] == 0:
                return 0.0
            continue
        if A <= 0:
            continue
        lam = (-B + np.sqrt(B * B - 4 * A * C)) / (2 * A)  # C < 0: one positive root
        sz = a[iz] + lam * b[iz]
        if (sz > 0) == with_z or sz == 0:
            best = min(best, lam)
    return float(best)


BOUNDARY_LAYER = 0.5  # boundary-layer decay length / h, calibrated on O'Brien laminate A


def _edge_components(sig_g: np.ndarray, n: np.ndarray, tdir: np.ndarray) -> np.ndarray:
    """Ply stresses (n_plies, 3: sx, sy, txy) -> normal and shear traction on an
    edge with in-plane normal ``n`` and tangent ``tdir``: (n_plies, 2)."""
    S = np.stack([np.stack([sig_g[:, 0], sig_g[:, 2]], -1),
                  np.stack([sig_g[:, 2], sig_g[:, 1]], -1)], -2)  # (n,2,2)
    tr = S @ n
    return np.stack([tr @ n, tr @ tdir], -1)


def free_edge_delamination(lam: Laminate, abd: clt.ABD, N: Sequence[float],
                           res_t: Optional[clt.CLTResult] = None, kappa_bl: float = BOUNDARY_LAYER):
    """Free-edge delamination onset load factor (Kim & Soni average stress,
    quadratic criterion), the critical interface (index of the ply above it)
    and the edge orientation [deg] (direction of the edge normal).

    A free edge exists parallel to a principal direction of the in-plane load:
    the edge parallel to principal load N_i is traction free when the other
    principal load is relieved there, so each principal load is checked as a
    uniaxial load on its own (this recovers the straight-edge coupon). At every
    interface the sublaminate above it transfers its edge-normal force F_n,
    edge-tangential shear force F_t and peeling moment M_z through
    interlaminar stresses in a boundary layer of decay length
    lambda = ``kappa_bl`` * h (Pipes & Pagano: of the order of the laminate
    thickness). Averaged over b0 = one ply thickness (Kim & Soni):
        tau = F (1 - exp(-b0/lambda)) / b0,  sigma_z = M_z exp(-b0/lambda) / lambda^2.
    Returns (inf, -1, nan) when no interlaminar stress develops."""
    m = lam.material
    t = lam.thicknesses
    z = lam.z
    zm = 0.5 * (z[:-1] + z[1:])
    lam_bl = kappa_bl * lam.thickness
    T = np.array([[N[0], N[2]], [N[2], N[1]]], float)
    vals, vecs = np.linalg.eigh(T)
    sig_r = None if res_t is None else res_t.stress_global.mean(axis=1)
    strengths = np.array([m.Zt, m.S13, m.S13])
    best, where = np.inf, (-1, np.nan)
    for i in range(2):
        Ni, vi, vj = vals[i], vecs[:, i], vecs[:, 1 - i]
        if abs(Ni) < 1e-9 * max(np.abs(vals).max(), 1e-30) and sig_r is None:
            continue
        Nu = Ni * np.array([vi[0] ** 2, vi[1] ** 2, vi[0] * vi[1]])  # uniaxial principal load
        sig_m = clt.solve(lam, Nu, (0, 0, 0), abd).stress_global.mean(axis=1)
        em = _edge_components(sig_m, vj, vi)
        er = np.zeros_like(em) if sig_r is None else _edge_components(sig_r, vj, vi)
        for j in range(1, lam.n_plies):
            b0 = 0.5 * (t[j - 1] + t[j])
            f_t, f_s = (1 - np.exp(-b0 / lam_bl)) / b0, np.exp(-b0 / lam_bl) / lam_bl ** 2
            above = slice(j, lam.n_plies)
            lever = (zm[above] - z[j]) * t[above]

            def comps(e):
                return np.array([f_s * np.sum(e[above, 0] * lever),
                                 f_t * np.sum(e[above, 0] * t[above]),
                                 f_t * np.sum(e[above, 1] * t[above])])
            lam_d = _smallest_root(comps(er), comps(em), strengths, 0)
            if lam_d < best:
                best, where = lam_d, (j, float(np.degrees(np.arctan2(vj[1], vj[0])) % 180))
    return best, where[0], where[1]


def postbuckling_factor(lam_cr: float, lam_mat: float) -> float:
    """Effective-width ultimate load factor of a buckled plate (see module doc)."""
    if not np.isfinite(lam_cr) or lam_cr >= lam_mat:
        return float(lam_mat)
    return float(np.sqrt(max(lam_cr, 0.0) * lam_mat))


def analyze_laminate(lam: Laminate, N: Sequence[float], M: Sequence[float] = (0, 0, 0),
                     criterion: str = "hashin", progressive: bool = True,
                     thermal: bool = True,
                     buckling_panel: Optional[Tuple[float, float]] = BUCKLING_PANEL,
                     all_criteria: bool = True, env: Optional[Environment] = None,
                     delamination: bool = True) -> Dict:
    """Full numerical analysis of one laminate (specimen) under one load case.

    * The material is conditioned to the service environment ``env``
      (default: 21 C, dry): Chamis matrix degradation and free hygrothermal
      strains; plies cracked by the residual stresses alone are discounted.
    * Mechanical response to ``N``, ``M`` (CLT, B != 0 allowed).
    * Hygrothermal residual stresses (``thermal``) are included in every failure
      evaluation; load factors scale the mechanical load only.
    * Ply failure: all criteria in :data:`failure.CRITERIA`; ``criterion``
      governs FPF, safety factor, critical ply and progressive LPF.
    * Linear buckling of a simply supported ``buckling_panel`` (a x b) plate
      (Rayleigh-Ritz, D* = D - B A^-1 B) and effective-width post-buckling
      capacity.
    * Free-edge delamination onset (``delamination``).
    * structural_sf = min(material FPF, buckling, delamination);
      collapse_sf = min(post-buckling capacity, delamination).

    Displacement and strain outputs are the mechanical (load-induced) parts;
    ply stresses are total (residual + mechanical).
    """
    lam = condition(lam, env, thermal)
    m = lam.material
    residual = thermal and clt.has_free_strain(m)
    cracked_state = residual_cracking(lam, criterion) if residual else np.zeros(lam.n_plies, int)
    cracked = cracked_state > 0
    abd = clt.abd_matrices(lam, _ply_stiffness(m, cracked_state, 1e-3)) if cracked.any() \
        else clt.abd_matrices(lam)
    res = clt.solve(lam, N, M, abd)
    res_t = clt.solve(lam, (0, 0, 0), (0, 0, 0), abd, residual=True) if residual else None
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
        "n_cracked_plies": int(cracked.sum()),
        "conditioned_material": m,
    }
    for crit in (CRITERIA if all_criteria else (criterion,)):
        fi, R, mode = ply_strength_ratios(lam, res, crit, res_t, cracked)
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

    if cracked.any():
        # the residual stresses alone have already cracked a ply: first-ply
        # failure happened at zero mechanical load. (Counting only the further
        # fibre failures instead would make a colder / drier, fully cracked
        # laminate look several times safer than an intact one.)
        out["safety_factor"] = out["fpf_load_factor"] = out["fpf_load"] = 0.0
        out["fi_max"] = np.inf
    sf = out["safety_factor"]
    candidates = {"material": sf}
    if delamination:
        d_factor, d_int, d_edge = free_edge_delamination(lam, abd, N, res_t)
        out["delamination_load_factor"] = d_factor
        out["delamination_load"] = d_factor * N_mag if np.isfinite(d_factor) else np.inf
        out["delamination_interface"] = d_int
        out["delamination_edge"] = d_edge
        candidates["delamination"] = d_factor
    if buckling_panel is not None:
        Dstar = buckling.reduced_bending_stiffness(abd.A, abd.B, abd.D)
        lam_b = buckling.buckling_load_factor(Dstar, N, *buckling_panel)
        b_load, b_factor = buckling.buckling_load(lam_b, N)
        out["buckling_load_factor"] = b_factor
        out["buckling_load"] = b_load
        candidates["buckling"] = b_factor
        pb = postbuckling_factor(lam_b, sf)
        out["postbuckling_load_factor"] = pb
        out["collapse_sf"] = min(pb, candidates.get("delamination", np.inf))
    out["structural_sf"] = float(min(candidates.values()))
    out["governing_mode"] = min(candidates, key=candidates.get)

    if progressive:
        pr = progressive_failure(lam, N, M, criterion, thermal=thermal, init_state=cracked_state)
        out["lpf_load_factor"] = max(pr.lpf_load_factor, sf)
        out["lpf_load"] = out["lpf_load_factor"] * N_mag
        out["lpf_max_strain"] = pr.max_strain
        out["progressive_events"] = pr.events
    return out


def failure_index_sweep(lam: Laminate, N: Sequence[float], scales: np.ndarray,
                        criterion: str = "hashin", thermal: bool = True,
                        env: Optional[Environment] = None) -> np.ndarray:
    """Per-ply failure index for proportional mechanical load scaling (residual
    stresses held constant), shape (len(scales), n)."""
    lam = condition(lam, env, thermal)
    abd = clt.abd_matrices(lam)
    res_t = clt.solve(lam, (0, 0, 0), (0, 0, 0), abd, residual=True) if thermal else None
    m = lam.material
    S = failure._compliance(m)
    out = np.empty((len(scales), lam.n_plies))
    for i, s in enumerate(scales):
        res = clt.solve(lam, np.asarray(N) * s, abd=abd)
        sig = res.stress_local + (res_t.stress_local if res_t is not None else 0.0)
        fi = failure.evaluate(criterion, sig, sig @ S.T, m).fi
        out[i] = fi.max(axis=1)
    return out
