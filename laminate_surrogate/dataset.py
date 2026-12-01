"""Synthetic dataset generator (numerical ground truth from CLT + failure criteria).

Every *laminate configuration* (material variant + ply thickness + stacking
sequence) is analysed under several *load cases*. Each row of the dataset is
one (configuration, load case) pair. The column ``group`` holds the canonical
stacking-sequence signature; data splits are made on this column so that no
stacking sequence (and therefore no near-identical sample) appears in more
than one of train / validation / test.

Reproducibility: configuration ``i`` is generated from
``np.random.default_rng([seed, i])`` so results do not depend on the number of
worker processes.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import clt
from .analysis import analyze_laminate
from .failure import CRITERIA
from .laminate import (DEFAULT_ANGLES, LaminateGenerator, random_half_stack,
                       stacking_signature, symmetric)
from .materials import MATERIAL_NAMES, sample_material

LOAD_TYPES = ("uniaxial_x", "uniaxial_y", "shear", "biaxial", "combined")
MAT_KEYS = ("Vf", "E1", "E2", "G12", "nu12", "Xt", "Xc", "Yt", "Yc", "S", "rho", "t_ply")


def sample_load(rng: np.random.Generator, thickness: float,
                stress_range=(20.0, 800.0)) -> Dict:
    """Random in-plane load case [N/mm].

    The magnitude is set through the average laminate stress |N|/h drawn
    log-uniformly from ``stress_range`` [MPa], which keeps loads realistic for
    every laminate thickness.
    """
    kind = LOAD_TYPES[rng.integers(len(LOAD_TYPES))]
    if kind == "uniaxial_x":
        d = np.array([rng.choice([-1.0, 1.0]), 0.0, 0.0])
    elif kind == "uniaxial_y":
        d = np.array([0.0, rng.choice([-1.0, 1.0]), 0.0])
    elif kind == "shear":
        d = np.array([0.0, 0.0, rng.choice([-1.0, 1.0])])
    elif kind == "biaxial":
        d = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), 0.0])
    else:
        d = rng.normal(size=3)
    d = d / np.linalg.norm(d)
    sigma_avg = float(np.exp(rng.uniform(np.log(stress_range[0]), np.log(stress_range[1]))))
    N = d * sigma_avg * thickness
    return {"N": N, "load_type": kind, "sigma_avg": sigma_avg}


def _flatten(cfg_id: int, case: int, lam, half, balanced: bool, load: Dict,
             res: Dict, max_plies: int) -> Dict:
    m = lam.material
    row: Dict = {"config_id": cfg_id, "group": stacking_signature(half), "load_case": case,
                 "material": m.name, "balanced": int(balanced)}
    for k in MAT_KEYS:
        row[k] = getattr(m, k)
    row["n_plies"] = lam.n_plies
    row["thickness"] = lam.thickness
    row["areal_mass"] = lam.areal_mass
    row["stacking"] = lam.stacking_string()
    pad = np.full(max_plies, np.nan)
    ang = pad.copy()
    ang[: lam.n_plies] = lam.angles
    for i in range(max_plies):
        row[f"angle_{i:02d}"] = ang[i]
    row["Nx"], row["Ny"], row["Nxy"] = (float(v) for v in load["N"])
    row["N_mag"] = res["N_mag"]
    row["load_type"] = load["load_type"]

    # ---- outputs (ground truth)
    A, D = res["A"], res["D"]
    for (i, j), nm in {(0, 0): "11", (0, 1): "12", (1, 1): "22", (0, 2): "16",
                       (1, 2): "26", (2, 2): "66"}.items():
        row[f"A{nm}"] = A[i, j]
        row[f"D{nm}"] = D[i, j]
    for k in ("Ex", "Ey", "Gxy", "nuxy", "Exf", "Eyf", "max_abs_strain", "max_displacement",
              "fi_max", "safety_factor", "fpf_load_factor", "fpf_load", "critical_ply",
              "lpf_load_factor", "lpf_load"):
        row[k] = res[k]
    row["eps_x"], row["eps_y"], row["gamma_xy"] = (float(v) for v in res["eps0"])
    for c in CRITERIA:
        row[f"{c}_fi_max"] = res[f"{c}_fi_max"]
        row[f"{c}_R_min"] = res[f"{c}_R_min"]
        row[f"{c}_critical_ply"] = res[f"{c}_critical_ply"]
    row["critical_mode"] = res[f"{res['criterion']}_critical_mode"]
    sig = res["ply_stress_local"]
    for name, col in (("s1", 0), ("s2", 1), ("t12", 2)):
        v = pad.copy()
        v[: lam.n_plies] = sig[:, col]
        for i in range(max_plies):
            row[f"{name}_{i:02d}"] = v[i]
    v = pad.copy()
    v[: lam.n_plies] = res["ply_R"]
    for i in range(max_plies):
        row[f"R_{i:02d}"] = v[i]
    return row


def generate_config(cfg_id: int, seed: int, n_load_cases: int, gen_kwargs: Dict,
                    materials: Sequence[str], criterion: str, stress_range,
                    t_range, scatter: float) -> List[Dict]:
    rng = np.random.default_rng([seed, cfg_id])
    gen = LaminateGenerator(**gen_kwargs)
    mat_name = materials[rng.integers(len(materials))]
    mat = sample_material(rng, mat_name, scatter=scatter, t_range=t_range)
    n_half = int(rng.integers(gen.min_plies // 2, gen.max_plies // 2 + 1))
    balanced = bool(rng.random() < gen.balanced_fraction)
    half = random_half_stack(rng, n_half, gen.allowed_angles, balanced)
    lam = symmetric(half, mat)
    abd = clt.abd_matrices(lam)
    rows = []
    for case in range(n_load_cases):
        load = sample_load(rng, lam.thickness, stress_range)
        res = analyze_laminate(lam, load["N"], criterion=criterion, abd=abd)
        row = _flatten(cfg_id, case, lam, half, balanced, load, res, gen.max_plies)
        rows.append(row)
    return rows


def _worker(args):
    ids, kw = args
    out = []
    for i in ids:
        out.extend(generate_config(i, **kw))
    return out


def generate_dataset(n_configs: int = 10000, n_load_cases: int = 4, seed: int = 42,
                     allowed_angles: Sequence[float] = DEFAULT_ANGLES,
                     min_plies: int = 4, max_plies: int = 24,
                     balanced_fraction: float = 0.5,
                     materials: Optional[Sequence[str]] = None,
                     criterion: str = "tsai_wu", stress_range=(20.0, 800.0),
                     t_range=(0.10, 0.30), scatter: float = 0.03,
                     n_workers: Optional[int] = None, start_id: int = 0,
                     verbose: bool = True) -> pd.DataFrame:
    """Generate the synthetic dataset. Use ``start_id`` to *expand* an existing set."""
    kw = dict(seed=seed, n_load_cases=n_load_cases,
              gen_kwargs=dict(allowed_angles=tuple(allowed_angles), min_plies=min_plies,
                              max_plies=max_plies, balanced_fraction=balanced_fraction),
              materials=tuple(materials or MATERIAL_NAMES), criterion=criterion,
              stress_range=tuple(stress_range), t_range=tuple(t_range), scatter=scatter)
    ids = np.arange(start_id, start_id + n_configs)
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.perf_counter()
    if n_workers == 1:
        rows = _worker((ids, kw))
    else:
        chunks = [(c, kw) for c in np.array_split(ids, n_workers * 8) if len(c)]
        rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for part in ex.map(_worker, chunks):
                rows.extend(part)
    df = pd.DataFrame(rows)
    n0 = len(df)
    num = df.select_dtypes(include=[np.number]).drop(
        columns=[c for c in df.columns if c.startswith(("angle_", "s1_", "s2_", "t12_", "R_"))])
    df = df[np.isfinite(num.to_numpy()).all(axis=1)].reset_index(drop=True)
    if verbose:
        dt = time.perf_counter() - t0
        print(f"Generated {len(df)} samples ({n_configs} configurations x {n_load_cases} "
              f"load cases, {n0 - len(df)} rejected) in {dt:.1f} s using {n_workers} workers")
    return df


def validate_dataset(df: pd.DataFrame) -> Dict[str, bool]:
    """Physical sanity checks on a generated dataset."""
    checks = {
        "positive_moduli": bool((df[["E1", "E2", "G12", "Ex", "Ey", "Gxy"]] > 0).all().all()),
        "E1_gt_E2": bool((df["E1"] > df["E2"]).all()),
        "positive_strengths": bool((df[["Xt", "Xc", "Yt", "Yc", "S"]] > 0).all().all()),
        "Vf_in_range": bool(df["Vf"].between(0.3, 0.75).all()),
        "even_symmetric_ply_count": bool((df["n_plies"] % 2 == 0).all()),
        "A_positive_definite": bool(((df["A11"] > 0) & (df["A22"] > 0) & (df["A66"] > 0)
                                     & (df["A11"] * df["A22"] > df["A12"] ** 2)).all()),
        "positive_safety_factor": bool((df["safety_factor"] > 0).all()),
        "lpf_ge_fpf": bool((df["lpf_load_factor"] >= df["fpf_load_factor"] * (1 - 1e-9)).all()),
        "critical_ply_in_range": bool((df["critical_ply"] < df["n_plies"]).all()),
    }
    return checks
