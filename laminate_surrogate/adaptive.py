"""Adaptive sampling: grow the training set where the surrogate is weak.

An optimiser driven by a surrogate seeks extreme designs, and these are often
the designs that random sampling covers worst (e.g. strongly coupled,
unbalanced layups). Each adaptive round therefore

1. draws random *design problems* (material, load, permitted angles,
   constraints) and runs NSGA-II with the current surrogate on each, collecting
   the designs the optimiser ends up with;
2. adds strongly coupled layups from :func:`laminate.coupled_half_stack`;
3. labels all candidates with the CLT solver (ground truth);
4. keeps the candidates with the largest surrogate error (plus a random share
   for diversity) as new training data.

Because CLT is cheap here, candidates are selected on their *true* error.
With an expensive solver one would select on a cheaper proxy (ensemble
disagreement, distance to the training data); note that ensemble disagreement
was found to be a weak error indicator for this problem.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd

from .dataset import sample_load
from .evaluation import critical_ply_metrics
from .laminate import DEFAULT_ANGLES, stacking_signature
from .materials import MATERIAL_NAMES, get_material
from .optimization import NSGA2, DesignProblem, NSGA2Config
from .preprocessing import _fwd, target_values

ANGLE_SETS = (
    (0, 45, -45, 90),
    (0, 30, -30, 60, -60, 90),
    (0, 15, -15, 45, -45, 75, -75, 90),
    tuple(DEFAULT_ANGLES),
    (0, 30, -30, 90),
    (0, 45, -45),
    (15, -15, 45, -45, 75, -75),
    (0, 60, -60, 90),
)
ERROR_TARGETS = ("safety_factor", "structural_sf", "fpf_load", "max_displacement", "lpf_load",
                 "A11", "fi_max")


def random_design_problem(rng: np.random.Generator, max_plies: int = 24,
                          stress_range=(20.0, 800.0)) -> DesignProblem:
    """A random but sensible laminate design problem (nominal material)."""
    mat = get_material(MATERIAL_NAMES[rng.integers(len(MATERIAL_NAMES))])
    angles = ANGLE_SETS[rng.integers(len(ANGLE_SETS))]
    n_max = int(rng.choice([p for p in (12, 16, 20, 24) if p <= max_plies]))
    h_ref = mat.t_ply * int(rng.integers(6, n_max + 1))
    N = sample_load(rng, h_ref, (80.0, 600.0))["N"]
    return DesignProblem(
        material=mat, N=N, allowed_angles=angles, min_plies=4, max_plies=n_max,
        max_thickness=n_max * mat.t_ply, max_displacement=float(rng.uniform(1.0, 6.0)),
        min_safety_factor=float(rng.uniform(1.0, 2.5)),
        stiffness_metric=str(rng.choice(["A11", "A22", "A66"])),
        training_stress_range=tuple(stress_range), balanced=False)


def optimizer_candidates(evaluator: Callable, problems: Sequence[DesignProblem],
                         pop_size: int = 100, generations: int = 60, seed: int = 0,
                         extra_loads: int = 1, stress_range=(20.0, 800.0),
                         source: str = "optimizer") -> List[Dict]:
    """Designs in the final NSGA-II populations (one run per problem).

    Each design is returned under its problem's design load plus
    ``extra_loads`` random load cases, as dicts for
    :func:`dataset.label_designs`.
    """
    rng = np.random.default_rng(seed)
    out: List[Dict] = []
    for k, prob in enumerate(problems):
        res = NSGA2(prob, evaluator, NSGA2Config(pop_size=pop_size, generations=generations,
                                                 seed=seed + k, verbose=False)).run()
        seen = set()
        for lam in res.laminates:
            half = [float(a) for a in lam.angles[: lam.n_plies // 2]]
            key = stacking_signature(half)
            if key in seen:
                continue
            seen.add(key)
            loads = [(np.asarray(prob.N, float), "design")]
            loads += [(sample_load(rng, lam.thickness, stress_range)["N"], "random")
                      for _ in range(extra_loads)]
            for j, (N, kind) in enumerate(loads):
                out.append({"half": half, "material": prob.material, "N": N,
                            "load_type": kind, "load_case": j, "source": source})
    return out


def in_training_range(df: pd.DataFrame, stress_range=(20.0, 800.0)) -> np.ndarray:
    s = df["N_mag"].to_numpy() / df["thickness"].to_numpy()
    return (s >= stress_range[0]) & (s <= stress_range[1])


def error_score(df: pd.DataFrame, pred: Dict[str, np.ndarray]) -> np.ndarray:
    """Mean absolute log-error over key targets plus the error of the inverse
    buckling load in its training transform."""
    errs = [np.abs(np.log(np.maximum(pred[t], 1e-12) / np.maximum(df[t].to_numpy(), 1e-12)))
            for t in ERROR_TARGETS]
    for key in ("buckling_inv", "delam_inv"):
        if key in pred:
            q = target_values(df, key)
            errs.append(np.abs(_fwd(pred[key], "inv") - _fwd(q, "inv")))
    return np.mean(errs, axis=0)


def select_by_error(df: pd.DataFrame, pred: Dict[str, np.ndarray], budget: int,
                    rng: np.random.Generator, top_fraction: float = 0.7) -> np.ndarray:
    """Row indices: the ``top_fraction`` worst-predicted plus a random remainder."""
    n = len(df)
    if budget >= n:
        return np.arange(n)
    score = error_score(df, pred)
    n_top = int(round(top_fraction * budget))
    order = np.argsort(-score)
    top = order[:n_top]
    rest = rng.choice(order[n_top:], size=budget - n_top, replace=False)
    return np.sort(np.concatenate([top, rest]))


def stress_metrics(df: pd.DataFrame, pred: Dict[str, np.ndarray],
                   max_plies: int = 24) -> Dict[str, float]:
    """Accuracy summary used for the before/after comparison."""
    e = np.abs(pred["safety_factor"] / df["safety_factor"].to_numpy() - 1)
    lf = np.log(pred["fpf_load"]) - np.log(df["fpf_load"].to_numpy())
    lt = np.log(df["fpf_load"].to_numpy())
    out = {
        "n": len(df),
        "SF_median_err_pct": 100 * float(np.median(e)),
        "SF_p95_err_pct": 100 * float(np.percentile(e, 95)),
        "structural_SF_median_err_pct": 100 * float(np.median(np.abs(
            pred["structural_sf"] / df["structural_sf"].to_numpy() - 1)))
        if "structural_sf" in pred and "structural_sf" in df else float("nan"),
        "SF_frac_err_gt10_pct": 100 * float(np.mean(e > 0.10)),
        "SF_max_err_pct": 100 * float(np.max(e)),
        "fpf_load_R2_log": float(1 - np.sum(lf ** 2) / np.sum((lt - lt.mean()) ** 2)),
    }
    if "critical_ply" in pred:  # not available for the scikit-learn baselines
        cp = critical_ply_metrics(df, pred["critical_ply"], max_plies)
        out["critical_ply_exact_pct"] = 100 * cp["critical_ply_accuracy"]
        out["critical_orientation_pct"] = 100 * cp["critical_orientation_accuracy"]
        out["critical_ply_tol2_pct"] = 100 * cp["critical_ply_acc_tol2"]
    return out
