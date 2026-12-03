"""Multi-objective laminate design optimisation (NSGA-II, implemented from scratch).

Design variables
    Symmetric laminate ``[θ_1/.../θ_n]s`` with n_half in [min_plies/2, max_plies/2]
    and every θ_i taken from the permitted angle set. Material, ply thickness and
    the design load case are fixed by the user.

Objectives (all minimised internally)
    weight          areal mass [kg/m²]           (exact, geometry only)
    (safety factor = structural SF = min(material first-ply failure, buckling))
    -stiffness      -A11 (or Ex, A22, ...)        (surrogate)
    -failure load   -first-ply-failure load       (surrogate)
    failure index   max Tsai-Wu failure index     (surrogate)

Constraints
    max displacement <= limit, safety factor >= limit, n_plies <= limit,
    thickness <= limit, permitted angles (by encoding) and an optional
    *surrogate validity* constraint (average stress inside the training range).

Feasibility uses Deb's constrained-domination principle. The optimiser only
calls the evaluator passed to it - the surrogate by default - and the final
Pareto designs are **re-verified with the CLT solver** by ``verify_designs``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .analysis import analyze_laminate, condition, residual_cracking
from .materials import Environment
from .laminate import Laminate, stacking_signature, symmetric
from .materials import Lamina


@dataclass
class DesignProblem:
    material: Lamina
    N: Sequence[float]  # design load [N/mm]
    allowed_angles: Sequence[float] = (0, 45, -45, 90)
    min_plies: int = 4
    max_plies: int = 24
    max_thickness: float = 5.0  # mm
    max_displacement: float = 2.0  # mm (reference 500x500 mm panel)
    min_safety_factor: float = 1.5
    stiffness_metric: str = "A11"
    surrogate_margin: float = 0.05  # extra margin on surrogate-predicted constraints
    balanced: bool = False  # require A16 = A26 = 0 (no shear-extension coupling)
    training_stress_range: Tuple[float, float] = (20.0, 800.0)  # |N|/h validity range
    objectives: Sequence[str] = ("weight", "stiffness", "failure_load", "failure_index")
    env: Optional[Environment] = None  # service environment (default 21 C, dry)
    # uncertainty penalty: surrogate constraints use the conservative bounds
    # SF·exp(-z·s_SF) and d·exp(+z·s_d), with s = sqrt(s_ens² + s0²): s_ens is the
    # ensemble spread of log(prediction), the floor s0 stops the optimiser from
    # escaping into regions where all members agree but are wrong together
    uncertainty_z: float = 0.0
    uncertainty_floor: float = 0.0

    @property
    def n_half_max(self) -> int:
        return self.max_plies // 2

    @property
    def n_half_min(self) -> int:
        return max(1, self.min_plies // 2)

    def decode(self, genome: np.ndarray) -> Laminate:
        n_half = int(genome[0])
        half = [float(self.allowed_angles[int(g)]) for g in genome[1:1 + n_half]]
        return symmetric(half, self.material, name=stacking_signature(half))


def shear_coupling(lam: Laminate) -> float:
    """Exact, material-independent measure of in-plane shear-extension coupling.

    A16 and A26 depend on the layup only through the lamination-parameter sums
    V2 = Σ t_k sin 2θ_k / h and V4 = Σ t_k sin 4θ_k / h; both vanish for a
    balanced laminate. Returns |V2| + |V4| (0 = no coupling).
    """
    th = np.deg2rad(lam.angles)
    t = lam.thicknesses / lam.thickness
    return float(abs(np.sum(t * np.sin(2 * th))) + abs(np.sum(t * np.sin(4 * th))))


# ---------------------------------------------------------------------------
# Evaluators: return dict of arrays with keys
#   weight, stiffness, failure_load, failure_index, safety_factor, displacement
# ---------------------------------------------------------------------------
def cure_cracked(problem: DesignProblem, lams: List[Laminate],
                 cache: Optional[Dict] = None) -> np.ndarray:
    """Exact check (solver, no load): does any ply crack under the hygrothermal
    residual stresses alone? Such designs have FPF = 0 and are absent from the
    training data, so the surrogate cannot recognise them. ``cache`` (dict)
    memoises the result per stacking sequence (NSGA-II revisits many)."""
    out = np.empty(len(lams), bool)
    for i, l in enumerate(lams):
        key = (l.material.name, problem.env, tuple(np.round(l.angles, 6)),
               tuple(np.round(l.thicknesses, 9)))
        if cache is not None and key in cache:
            out[i] = cache[key]
            continue
        out[i] = bool(residual_cracking(condition(l, problem.env)).any())
        if cache is not None:
            cache[key] = out[i]
    return out


def surrogate_evaluator(surrogate) -> Callable:
    from .training import design_frame
    cache: Dict = {}

    def evaluate(problem: DesignProblem, lams: List[Laminate]) -> Dict[str, np.ndarray]:
        df = design_frame(lams, problem.N, surrogate.pre.max_plies, problem.env)
        p = surrogate.predict(df)
        ev = {
            "weight": np.array([l.areal_mass for l in lams]),
            "thickness": np.array([l.thickness for l in lams]),
            "coupling": np.array([shear_coupling(l) for l in lams]),
            "cure_cracked": cure_cracked(problem, lams, cache),
            "stiffness": p[problem.stiffness_metric],
            "failure_load": p["fpf_load"],
            "failure_index": p["fi_max"],
            "safety_factor": p["structural_sf"],  # min(material, buckling, delamination)
            "displacement": p["max_displacement"],
        }
        if problem.uncertainty_z > 0:
            s = surrogate.log_spread(df, ("structural_sf", "max_displacement"))
            s = {k: np.sqrt(v ** 2 + problem.uncertainty_floor ** 2) for k, v in s.items()}
            ev["sf_spread"] = s["structural_sf"]
            ev["safety_factor_lcb"] = ev["safety_factor"] * np.exp(
                -problem.uncertainty_z * s["structural_sf"])
            ev["displacement_ucb"] = ev["displacement"] * np.exp(
                problem.uncertainty_z * s["max_displacement"])
        return ev
    evaluate.is_surrogate = True
    return evaluate


def clt_evaluator() -> Callable:
    def evaluate(problem: DesignProblem, lams: List[Laminate]) -> Dict[str, np.ndarray]:
        rs = [analyze_laminate(l, problem.N, progressive=False, all_criteria=False,
                               env=problem.env)
              for l in lams]
        stiff = {"A11": lambda r: r["A"][0, 0], "A22": lambda r: r["A"][1, 1],
                 "A66": lambda r: r["A"][2, 2], "Ex": lambda r: r["Ex"],
                 "Ey": lambda r: r["Ey"], "Gxy": lambda r: r["Gxy"],
                 "D11": lambda r: r["D"][0, 0]}[problem.stiffness_metric]
        return {
            "weight": np.array([l.areal_mass for l in lams]),
            "thickness": np.array([l.thickness for l in lams]),
            "coupling": np.array([shear_coupling(l) for l in lams]),
            "stiffness": np.array([stiff(r) for r in rs]),
            "failure_load": np.array([r["fpf_load"] for r in rs]),
            "failure_index": np.array([r["fi_max"] for r in rs]),
            "safety_factor": np.array([r["structural_sf"] for r in rs]),
            "displacement": np.array([r["max_displacement"] for r in rs]),
        }
    evaluate.is_surrogate = False
    return evaluate


def objectives_and_violation(problem: DesignProblem, ev: Dict[str, np.ndarray],
                             surrogate: bool) -> Tuple[np.ndarray, np.ndarray]:
    sign = {"weight": 1.0, "stiffness": -1.0, "failure_load": -1.0, "failure_index": 1.0}
    F = np.stack([sign[o] * ev[o] for o in problem.objectives], axis=1)
    margin = problem.surrogate_margin if surrogate else 0.0
    sf_req = problem.min_safety_factor * (1 + margin)
    d_allow = problem.max_displacement * (1 - margin)
    sf = ev.get("safety_factor_lcb", ev["safety_factor"]) if surrogate else ev["safety_factor"]
    disp = ev.get("displacement_ucb", ev["displacement"]) if surrogate else ev["displacement"]
    cv = (np.maximum(0, sf_req - sf) / sf_req
          + np.maximum(0, disp - d_allow) / d_allow
          + np.maximum(0, ev["thickness"] - problem.max_thickness) / problem.max_thickness)
    if problem.balanced:
        cv = cv + np.maximum(0.0, ev["coupling"] - 1e-9)  # geometric, exact (no surrogate)
    if "cure_cracked" in ev:  # exact residual-stress check (no surrogate)
        cv = cv + ev["cure_cracked"].astype(float)
    if surrogate:
        s_avg = np.linalg.norm(problem.N) / ev["thickness"]
        lo, hi = problem.training_stress_range
        cv = cv + np.maximum(0, lo - s_avg) / lo + np.maximum(0, s_avg - hi) / hi
    return F, cv


# ---------------------------------------------------------------------------
# NSGA-II core
# ---------------------------------------------------------------------------
def non_dominated_sort(F: np.ndarray, cv: np.ndarray) -> List[np.ndarray]:
    n = len(F)
    feas = cv <= 0
    # vectorised pairwise domination
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    dom_feas = le & lt & feas[:, None] & feas[None, :]
    dom_cv = (cv[:, None] < cv[None, :]) & ~(feas[:, None] & feas[None, :])
    dom = dom_feas | dom_cv  # dom[i, j]: i dominates j
    n_dom = dom.sum(0)
    fronts, current = [], np.where(n_dom == 0)[0]
    assigned = np.zeros(n, bool)
    while current.size:
        fronts.append(current)
        assigned[current] = True
        n_dom = n_dom - dom[current].sum(0)
        current = np.where((n_dom == 0) & ~assigned)[0]
    return fronts


def crowding_distance(F: np.ndarray) -> np.ndarray:
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for j in range(m):
        o = np.argsort(F[:, j])
        rng = F[o[-1], j] - F[o[0], j]
        d[o[0]] = d[o[-1]] = np.inf
        if rng > 0:
            d[o[1:-1]] += (F[o[2:], j] - F[o[:-2], j]) / rng
    return d


@dataclass
class NSGA2Config:
    pop_size: int = 120
    generations: int = 150
    crossover_prob: float = 0.9
    mutation_prob: Optional[float] = None  # per angle gene; default 1/n_half_max
    seed: int = 0
    verbose: bool = True


@dataclass
class OptimizationResult:
    genomes: np.ndarray
    F: np.ndarray
    cv: np.ndarray
    evals: Dict[str, np.ndarray]
    laminates: List[Laminate]
    history: List[Dict] = field(default_factory=list)
    n_evaluations: int = 0
    runtime_s: float = 0.0

    def pareto_mask(self) -> np.ndarray:
        fronts = non_dominated_sort(self.F, self.cv)
        m = np.zeros(len(self.F), bool)
        m[fronts[0]] = True
        return m & (self.cv <= 0)

    def to_frame(self, mask: Optional[np.ndarray] = None) -> pd.DataFrame:
        mask = np.ones(len(self.F), bool) if mask is None else mask
        rows = []
        for i in np.where(mask)[0]:
            lam = self.laminates[i]
            r = {"stacking": lam.stacking_string(), "n_plies": lam.n_plies,
                 "thickness_mm": lam.thickness, "constraint_violation": self.cv[i]}
            for k, v in self.evals.items():
                r[k] = v[i]
            rows.append(r)
        return pd.DataFrame(rows)


class NSGA2:
    def __init__(self, problem: DesignProblem, evaluator: Callable, cfg: NSGA2Config):
        self.p, self.ev, self.cfg = problem, evaluator, cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.n_genes = 1 + problem.n_half_max
        self.n_eval = 0

    # ------------------------------------------------------------- operators
    def _random(self, n: int) -> np.ndarray:
        g = np.zeros((n, self.n_genes), int)
        g[:, 0] = self.rng.integers(self.p.n_half_min, self.p.n_half_max + 1, n)
        g[:, 1:] = self.rng.integers(len(self.p.allowed_angles), size=(n, self.n_genes - 1))
        return g

    def _canonical(self, g: np.ndarray) -> np.ndarray:
        g = g.copy()
        for row in g:
            row[1 + row[0]:] = 0  # inactive genes do not change the design
        return g

    def _crossover(self, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c1, c2 = a.copy(), b.copy()
        if self.rng.random() < self.cfg.crossover_prob:
            # one-point crossover on the angle string keeps sub-stacks together
            cut = self.rng.integers(1, self.n_genes)
            c1[cut:], c2[cut:] = b[cut:], a[cut:]
            if self.rng.random() < 0.5:
                c1[0], c2[0] = b[0], a[0]
        return c1, c2

    def _mutate(self, g: np.ndarray) -> np.ndarray:
        pm = self.cfg.mutation_prob or 1.0 / self.p.n_half_max
        g = g.copy()
        flip = self.rng.random(self.n_genes - 1) < pm
        g[1:][flip] = self.rng.integers(len(self.p.allowed_angles), size=flip.sum())
        if self.rng.random() < 0.2:
            g[0] = np.clip(g[0] + self.rng.choice([-1, 1]), self.p.n_half_min, self.p.n_half_max)
        if self.rng.random() < 0.1 and g[0] > 1:  # swap two plies (stacking order)
            i, j = self.rng.choice(g[0], 2, replace=False) + 1
            g[i], g[j] = g[j], g[i]
        return g

    def _evaluate(self, G: np.ndarray):
        lams = [self.p.decode(g) for g in G]
        ev = self.ev(self.p, lams)
        F, cv = objectives_and_violation(self.p, ev, getattr(self.ev, "is_surrogate", True))
        self.n_eval += len(G)
        return F, cv, ev, lams

    def _tournament(self, rank: np.ndarray, crowd: np.ndarray, n: int) -> np.ndarray:
        a = self.rng.integers(len(rank), size=n)
        b = self.rng.integers(len(rank), size=n)
        better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b]))
        return np.where(better, a, b)

    @staticmethod
    def _rank_crowd(F, cv):
        fronts = non_dominated_sort(F, cv)
        rank = np.empty(len(F), int)
        crowd = np.empty(len(F))
        for r, fr in enumerate(fronts):
            rank[fr] = r
            crowd[fr] = crowding_distance(F[fr])
        return fronts, rank, crowd

    # ------------------------------------------------------------------ run
    def run(self) -> OptimizationResult:
        t0 = time.perf_counter()
        N = self.cfg.pop_size
        G = self._canonical(self._random(N))
        F, cv, ev, lams = self._evaluate(G)
        history = []
        for gen in range(self.cfg.generations):
            _, rank, crowd = self._rank_crowd(F, cv)
            parents = self._tournament(rank, crowd, N)
            kids = []
            for i in range(0, N, 2):
                c1, c2 = self._crossover(G[parents[i]], G[parents[(i + 1) % N]])
                kids += [self._mutate(c1), self._mutate(c2)]
            K = self._canonical(np.array(kids[:N]))
            FK, cvK, evK, lamsK = self._evaluate(K)
            # merge and remove duplicate designs
            GA = np.vstack([G, K])
            FA, cvA = np.vstack([F, FK]), np.concatenate([cv, cvK])
            evA = {k: np.concatenate([ev[k], evK[k]]) for k in ev}
            lamsA = lams + lamsK
            _, uniq = np.unique(GA, axis=0, return_index=True)
            uniq = np.sort(uniq)
            GA, FA, cvA, lamsA = GA[uniq], FA[uniq], cvA[uniq], [lamsA[i] for i in uniq]
            evA = {k: v[uniq] for k, v in evA.items()}
            fronts, _, _ = self._rank_crowd(FA, cvA)
            sel: List[int] = []
            for fr in fronts:
                if len(sel) + len(fr) <= N:
                    sel.extend(fr.tolist())
                else:
                    cd = crowding_distance(FA[fr])
                    sel.extend(fr[np.argsort(-cd)][: N - len(sel)].tolist())
                    break
            sel = np.array(sel)
            G, F, cv, lams = GA[sel], FA[sel], cvA[sel], [lamsA[i] for i in sel]
            ev = {k: v[sel] for k, v in evA.items()}
            feas = cv <= 0
            history.append({"generation": gen, "n_feasible": int(feas.sum()),
                            "min_weight_feasible": float(ev["weight"][feas].min()) if feas.any() else np.nan,
                            "max_failure_load_feasible": float(ev["failure_load"][feas].max()) if feas.any() else np.nan})
            if self.cfg.verbose and (gen % 25 == 0 or gen == self.cfg.generations - 1):
                print(f"  gen {gen:4d}: feasible {feas.sum():3d}/{N}  "
                      f"min weight {history[-1]['min_weight_feasible']:.3f} kg/m2  "
                      f"evals {self.n_eval}")
        return OptimizationResult(G, F, cv, ev, lams, history, self.n_eval,
                                  time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Verification of surrogate-optimised designs with the CLT solver
# ---------------------------------------------------------------------------
def calibrate_uncertainty_z(surrogate, df: pd.DataFrame, coverage: float = 0.9,
                            key: str = "structural_sf",
                            floor: Optional[float] = None) -> Dict[str, float]:
    """Choose the uncertainty-penalty multiplier z on labelled data ``df``.

    z is the ``coverage`` quantile of the standardised over-prediction
    (log ŷ - log y) / s, s = sqrt(s_ens² + floor²) (floor default: median
    ensemble spread on ``df``), so that the conservative bound ŷ·exp(-z·s) is at or
    below the solver value for that fraction of the designs. ``df`` should not
    have been used for training (the held-out stress test of optimiser-found
    layups is the natural choice).
    """
    pred = surrogate.predict(df)[key]
    s_ens = surrogate.log_spread(df, (key,))[key]
    floor = float(np.median(s_ens[np.isfinite(s_ens)])) if floor is None else float(floor)
    s = np.sqrt(s_ens ** 2 + floor ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.log(pred) - np.log(df[key].to_numpy(float))
        t = e / s
    ok = np.isfinite(t) & (s > 0)
    z = float(max(0.0, np.quantile(t[ok], coverage)))
    return {"z": z, "floor": floor, "coverage": coverage, "n": int(ok.sum()),
            "overprediction_rate_no_penalty": float(np.mean(e[ok] > 0)),
            "overprediction_rate_with_penalty": float(np.mean(e[ok] - z * s[ok] > 0)),
            "median_ensemble_spread": float(np.median(s_ens[ok])),
            "spearman_abs_err_vs_spread": float(pd.Series(np.abs(e[ok])).corr(
                pd.Series(s_ens[ok]), method="spearman"))}


def verify_designs(problem: DesignProblem, result: OptimizationResult,
                   mask: Optional[np.ndarray] = None) -> pd.DataFrame:
    mask = result.pareto_mask() if mask is None else mask
    idx = np.where(mask)[0]
    if idx.size == 0:  # no surrogate-feasible design: nothing to verify
        return pd.DataFrame(columns=["stacking", "n_plies", "thickness_mm", "weight_kg_m2",
                                     "feasible_clt"])
    lams = [result.laminates[i] for i in idx]
    clt_ev = clt_evaluator()(problem, lams)
    _, cv_clt = objectives_and_violation(problem, clt_ev, surrogate=False)
    rows = []
    for j, i in enumerate(idx):
        lam = result.laminates[i]
        r = {"stacking": lam.stacking_string(), "n_plies": lam.n_plies,
             "thickness_mm": lam.thickness, "weight_kg_m2": lam.areal_mass}
        for k in ("stiffness", "failure_load", "failure_index", "safety_factor", "displacement"):
            r[f"{k}_surrogate"] = result.evals[k][i]
            r[f"{k}_clt"] = clt_ev[k][j]
            r[f"{k}_rel_err"] = (result.evals[k][i] - clt_ev[k][j]) / max(abs(clt_ev[k][j]), 1e-12)
        if "safety_factor_lcb" in result.evals:
            r["safety_factor_lcb_surrogate"] = result.evals["safety_factor_lcb"][i]
            r["sf_spread_surrogate"] = result.evals["sf_spread"][i]
        r["feasible_clt"] = bool(cv_clt[j] <= 0)
        rows.append(r)
    return pd.DataFrame(rows).sort_values("weight_kg_m2").reset_index(drop=True)
