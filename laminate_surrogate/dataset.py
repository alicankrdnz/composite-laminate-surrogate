"""Synthetic dataset generator.

Nominal design inputs vs. hidden specimen
    Every *laminate configuration* is a nominal design: a material at a target
    fibre volume fraction, a nominal ply thickness and a symmetric stacking
    sequence. These nominal values are the model inputs (columns ``E1``, ...,
    ``t_ply``, ``angle_xx``). Each (configuration, load case) row is a separate
    *manufactured specimen* drawn with hidden tolerances (ply misalignment,
    ply-thickness and Vf variation, Weibull strength scatter, see
    :class:`materials.Tolerances`); the ground truth is computed for that
    specimen (CLT incl. B != 0, hygrothermal residual stresses, Hashin,
    progressive failure, plate buckling and post-buckling capacity, free-edge
    delamination). Every row also has a service environment (temperature and
    moisture content, a nominal design input). The specimen values are stored in ``act_*``
    columns for traceability only and must never be used as features.
    ``uncertainty: false`` reproduces the idealised, noise-free dataset.

Splits
    The column ``group`` holds the canonical (nominal) stacking-sequence
    signature; splits are made on it so that no stacking sequence appears in
    more than one of train / validation / test.

Reproducibility
    Configuration ``i`` is generated from ``default_rng([seed, i])`` and its
    specimen for load case ``j`` from ``default_rng([seed, i, j, 99])``, so the
    results do not depend on the number of worker processes, and
    :func:`relabel_dataset` reproduces :func:`generate_dataset` exactly.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .analysis import BUCKLING_PANEL, analyze_laminate
from .failure import CRITERIA
from .laminate import (DEFAULT_ANGLES, Laminate, LaminateGenerator, coupled_half_stack,
                       random_half_stack, stacking_signature, symmetric)
from .materials import (INPUT_KEYS, MATERIAL_NAMES, Environment, Lamina, Tolerances,
                        design_inputs, material_at_vf, sample_environment, sample_material,
                        sample_specimen)

LOAD_TYPES = ("uniaxial_x", "uniaxial_y", "shear", "biaxial", "combined")
MAT_KEYS = INPUT_KEYS + ("T_service", "moisture", "hyg_retention")
ACT_KEYS = ("Vf", "E1", "E2", "G12", "Xt", "Xc", "Yt", "Yc", "S")
SPECIMEN_SALT = 99
ENV_SALT = 77


def row_environment(material: Lamina, seed: int, cfg_id: int, case: int,
                    settings: Dict) -> Environment:
    """Service environment of one row (deterministic; fixed 21 C dry if the
    settings disable environment sampling)."""
    if not settings.get("environment", True):
        return Environment()
    rng = np.random.default_rng([int(seed), int(cfg_id), int(case), ENV_SALT])
    return sample_environment(rng, material)


def default_settings(**over) -> Dict:
    """Physics / uncertainty settings shared by every labelling routine."""
    s = {"criterion": "hashin", "thermal": True, "buckling_panel": tuple(BUCKLING_PANEL),
         "uncertainty": True, "tolerances": asdict(Tolerances()), "environment": True,
         "delamination": True}
    s.update({k: v for k, v in over.items() if v is not None})
    if s.get("buckling_panel") is not None:
        s["buckling_panel"] = tuple(s["buckling_panel"])
    return s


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


def make_specimen(nominal: Laminate, seed: int, cfg_id: int, case: int,
                  settings: Dict) -> Laminate:
    """The manufactured specimen of ``nominal`` for one row (deterministic)."""
    if not settings.get("uncertainty", True):
        return nominal
    rng = np.random.default_rng([int(seed), int(cfg_id), int(case), SPECIMEN_SALT])
    tol = Tolerances(**settings.get("tolerances", {}))
    mat, ang, t = sample_specimen(rng, nominal.material, nominal.angles, nominal.thicknesses,
                                  tol)
    return Laminate(ang, mat, t)


def analyze_row(nominal: Laminate, N, seed: int, cfg_id: int, case: int, settings: Dict,
                env: Optional[Environment] = None):
    """(specimen, environment, ground-truth result) for one row."""
    spec = make_specimen(nominal, seed, cfg_id, case, settings)
    env = env or row_environment(nominal.material, seed, cfg_id, case, settings)
    res = analyze_laminate(spec, N, criterion=settings["criterion"],
                           thermal=settings["thermal"],
                           buckling_panel=settings["buckling_panel"], env=env,
                           delamination=settings.get("delamination", True))
    return spec, env, res


def _flatten(cfg_id: int, case: int, nom: Laminate, spec: Laminate, half, load: Dict,
             res: Dict, max_plies: int, env: Optional[Environment] = None) -> Dict:
    m = nom.material
    row: Dict = {"config_id": cfg_id, "group": stacking_signature(half), "load_case": case,
                 "material": m.name, "balanced": int(nom.is_balanced())}
    # ---- nominal design inputs (properties conditioned to the service environment)
    row.update(design_inputs(m, env))
    row["n_plies"] = nom.n_plies
    row["thickness"] = nom.thickness
    row["areal_mass"] = nom.areal_mass
    row["stacking"] = nom.stacking_string()
    pad = np.full(max_plies, np.nan)
    ang = pad.copy()
    ang[: nom.n_plies] = nom.angles
    for i in range(max_plies):
        row[f"angle_{i:02d}"] = ang[i]
    row["Nx"], row["Ny"], row["Nxy"] = (float(v) for v in load["N"])
    row["N_mag"] = res["N_mag"]
    row["load_type"] = load["load_type"]

    # ---- hidden specimen (traceability only - never a model input)
    sm = spec.material
    for k in ACT_KEYS:
        row[f"act_{k}"] = getattr(sm, k)
    row["act_thickness"] = spec.thickness
    row["act_angle_dev_rms"] = float(np.sqrt(np.mean((spec.angles - nom.angles) ** 2)))
    row["act_B_norm"] = float(np.abs(res["B"]).max() / (np.abs(res["A"]).max() * spec.thickness))
    a2 = pad.copy()
    a2[: spec.n_plies] = spec.angles
    for i in range(max_plies):
        row[f"act_angle_{i:02d}"] = a2[i]

    # ---- outputs (ground truth of the specimen)
    A, D = res["A"], res["D"]
    for (i, j), nm in {(0, 0): "11", (0, 1): "12", (1, 1): "22", (0, 2): "16",
                       (1, 2): "26", (2, 2): "66"}.items():
        row[f"A{nm}"] = A[i, j]
        row[f"D{nm}"] = D[i, j]
    for k in ("Ex", "Ey", "Gxy", "nuxy", "Exf", "Eyf", "max_abs_strain", "max_displacement",
              "fi_max", "safety_factor", "fpf_load_factor", "fpf_load", "critical_ply",
              "lpf_load_factor", "lpf_load", "lpf_max_strain", "buckling_load_factor",
              "buckling_load", "postbuckling_load_factor", "collapse_sf",
              "delamination_load_factor", "delamination_load", "delamination_interface",
              "delamination_edge", "n_cracked_plies", "structural_sf", "governing_mode"):
        row[k] = res.get(k, np.nan)
    row["eps_x"], row["eps_y"], row["gamma_xy"] = (float(v) for v in res["eps0"])
    row["kappa_x"], row["kappa_y"], row["kappa_xy"] = (float(v) for v in res["kappa"])
    for c in CRITERIA:
        row[f"{c}_fi_max"] = res[f"{c}_fi_max"]
        row[f"{c}_R_min"] = res[f"{c}_R_min"]
        row[f"{c}_critical_ply"] = res[f"{c}_critical_ply"]
    row["critical_mode"] = res[f"{res['criterion']}_critical_mode"]
    sig = res["ply_stress_local"]
    for name, col in (("s1", 0), ("s2", 1), ("t12", 2)):
        v = pad.copy()
        v[: nom.n_plies] = sig[:, col]
        for i in range(max_plies):
            row[f"{name}_{i:02d}"] = v[i]
    v = pad.copy()
    v[: nom.n_plies] = res["ply_R"]
    for i in range(max_plies):
        row[f"R_{i:02d}"] = v[i]
    return row


def generate_config(cfg_id: int, seed: int, n_load_cases: int, gen_kwargs: Dict,
                    materials: Sequence[str], stress_range, t_range, settings: Dict,
                    scatter: float = 0.0, stack_mode: str = "random") -> List[Dict]:
    """One nominal configuration x ``n_load_cases`` specimens / loads.

    ``stack_mode``: "random" (uniform angles, ``balanced_fraction`` balanced) or
    "coupled" (:func:`coupled_half_stack`, strong shear-extension coupling).
    """
    rng = np.random.default_rng([seed, cfg_id])
    gen = LaminateGenerator(**gen_kwargs)
    mat_name = materials[rng.integers(len(materials))]
    mat = sample_material(rng, mat_name, scatter=scatter, t_range=t_range)
    n_half = int(rng.integers(gen.min_plies // 2, gen.max_plies // 2 + 1))
    if stack_mode == "coupled":
        half = coupled_half_stack(rng, n_half, gen.allowed_angles)
    else:
        balanced = bool(rng.random() < gen.balanced_fraction)
        half = random_half_stack(rng, n_half, gen.allowed_angles, balanced)
    nom = symmetric(half, mat)
    rows = []
    for case in range(n_load_cases):
        load = sample_load(rng, nom.thickness, stress_range)
        spec, env, res = analyze_row(nom, load["N"], seed, cfg_id, case, settings)
        rows.append(_flatten(cfg_id, case, nom, spec, half, load, res, gen.max_plies, env))
    return rows


def _worker(args):
    ids, kw = args
    out = []
    for i in ids:
        out.extend(generate_config(i, **kw))
    return out


def _clean(df: pd.DataFrame, verbose: bool, what: str) -> pd.DataFrame:
    """Drop rows with non-finite outputs or a laminate that already fails under
    the residual stresses alone (matrix cracking, fibre failure or delamination
    in cure / conditioning: first-ply failure at zero load, safety factor 0).
    Infinite delamination loads (no interlaminar stress) are valid."""
    n0 = len(df)
    num = df.select_dtypes(include=[np.number]).drop(
        columns=[c for c in df.columns
                 if c.startswith(("angle_", "act_angle_", "s1_", "s2_", "t12_", "R_"))
                 or c in ("delamination_load_factor", "delamination_load")])
    ok = np.isfinite(num.to_numpy()).all(axis=1)
    cure = df["safety_factor"].to_numpy() <= 1e-9
    if "structural_sf" in df:
        cure |= df["structural_sf"].to_numpy() <= 1e-9
    df = df[ok & ~cure].reset_index(drop=True)
    if verbose and n0 - len(df):
        print(f"  {what}: rejected {int((~ok).sum())} non-finite and {int((ok & cure).sum())} "
              f"cure-cracked specimens of {n0}")
    return df


def generate_dataset(n_configs: int = 10000, n_load_cases: int = 4, seed: int = 42,
                     allowed_angles: Sequence[float] = DEFAULT_ANGLES,
                     min_plies: int = 4, max_plies: int = 24,
                     balanced_fraction: float = 0.5,
                     materials: Optional[Sequence[str]] = None,
                     criterion: str = "hashin", stress_range=(20.0, 800.0),
                     t_range=(0.10, 0.30), scatter: float = 0.0,
                     n_workers: Optional[int] = None, start_id: int = 0,
                     verbose: bool = True, stack_mode: str = "random",
                     thermal: bool = True, buckling_panel=BUCKLING_PANEL,
                     uncertainty: bool = True, tolerances: Optional[Dict] = None,
                     environment: bool = True, delamination: bool = True
                     ) -> pd.DataFrame:
    """Generate the synthetic dataset. Use ``start_id`` to *expand* an existing set."""
    settings = default_settings(criterion=criterion, thermal=thermal,
                                buckling_panel=buckling_panel, uncertainty=uncertainty,
                                tolerances=tolerances, environment=environment,
                                delamination=delamination)
    kw = dict(seed=seed, n_load_cases=n_load_cases, stack_mode=stack_mode, settings=settings,
              gen_kwargs=dict(allowed_angles=tuple(allowed_angles), min_plies=min_plies,
                              max_plies=max_plies, balanced_fraction=balanced_fraction),
              materials=tuple(materials or MATERIAL_NAMES),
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
    df = _clean(pd.DataFrame(rows), verbose, "generate")
    if verbose:
        print(f"Generated {len(df)} samples ({n_configs} configurations x {n_load_cases} "
              f"load cases) in {time.perf_counter() - t0:.1f} s using {n_workers} workers")
    return df


def _label_one(d: Dict) -> Dict:
    nom = symmetric(d["half"], d["material"])
    load = {"N": np.asarray(d["N"], float), "load_type": d.get("load_type", "design")}
    case = d.get("load_case", 0)
    spec, env, res = analyze_row(nom, load["N"], d["seed"], d["cfg_id"], case, d["settings"],
                                 d.get("env"))
    row = _flatten(d["cfg_id"], case, nom, spec, d["half"], load, res, d["max_plies"], env)
    row["source"] = d.get("source", "")
    return row


def _label_chunk(chunk: List[Dict]) -> List[Dict]:
    return [_label_one(d) for d in chunk]


def label_designs(designs: Sequence[Dict], criterion: str = "hashin", max_plies: int = 24,
                  n_workers: Optional[int] = None, seed: int = 42,
                  settings: Optional[Dict] = None) -> pd.DataFrame:
    """Ground truth for arbitrary nominal designs (e.g. found by an optimiser).

    Each design is a dict with ``half`` (half stack), ``material`` (nominal
    Lamina), ``N`` (load), ``cfg_id`` and optional ``load_type``, ``load_case``,
    ``source``, ``env`` (Environment; default: drawn from cfg_id / load_case). A specimen is drawn per design (see :func:`make_specimen`).
    Rows are returned in input order (cure-cracked specimens are kept here
    with safety factor 0; use :func:`_clean` to drop them).
    """
    settings = settings or default_settings(criterion=criterion)
    items = [dict(d, max_plies=max_plies, seed=seed, settings=settings) for d in designs]
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
    if n_workers == 1 or len(items) < 200:
        rows = _label_chunk(items)
    else:
        chunks = [list(c) for c in np.array_split(np.array(items, dtype=object), n_workers * 4)
                  if len(c)]
        rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for part in ex.map(_label_chunk, chunks):
                rows.extend(part)
    return pd.DataFrame(rows)


def relabel_dataset(df: pd.DataFrame, settings: Optional[Dict] = None, seed: int = 42,
                    max_plies: int = 24, n_workers: Optional[int] = None,
                    drop_invalid: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Recompute every column of ``df`` (inputs and ground truth) with the
    current physics, keeping the nominal designs and loads.

    The nominal material is rebuilt from (material, Vf, t_ply) without any
    scatter, so relabelling reproduces :func:`generate_dataset` exactly for
    rows it generated. Row order is preserved; with ``drop_invalid`` the
    cure-cracked / non-finite rows are removed and the column ``orig_index``
    maps every remaining row to its index in ``df`` (needed to remap splits).
    """
    settings = settings or default_settings()
    angle_cols = [f"angle_{i:02d}" for i in range(max_plies)]
    ang = df[angle_cols].to_numpy(float)
    has_src = "source" in df.columns
    designs = []
    for i, r in enumerate(df.itertuples(index=False)):
        a = ang[i][np.isfinite(ang[i])]
        mat = material_at_vf(r.material, float(r.Vf), float(r.t_ply))
        designs.append({"half": [float(x) for x in a[: len(a) // 2]], "material": mat,
                        "N": [r.Nx, r.Ny, r.Nxy], "cfg_id": int(r.config_id),
                        "load_case": int(r.load_case), "load_type": r.load_type,
                        "source": getattr(r, "source", "") if has_src else ""})
    out = label_designs(designs, settings["criterion"], max_plies, n_workers, seed, settings)
    if not has_src:
        out = out.drop(columns=["source"])
    out["orig_index"] = np.arange(len(out))
    if drop_invalid:
        out = _clean(out, verbose, "relabel")
    return out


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
        "lpf_strain_within_collapse_limit": bool((df["lpf_max_strain"] <= 0.05 * (1 + 1e-9)).all()),
        "Xc_le_Xt": bool((df["Xc"] <= df["Xt"] * (1 + 1e-9)).all()),
        "critical_ply_in_range": bool((df["critical_ply"] < df["n_plies"]).all()),
    }
    if "act_Xt" in df.columns:
        checks["specimen_Xc_le_Xt"] = bool((df["act_Xc"] <= df["act_Xt"] * (1 + 1e-9)).all())
    if "structural_sf" in df.columns:
        checks["structural_sf_le_material_sf"] = bool(
            (df["structural_sf"] <= df["safety_factor"] * (1 + 1e-12)).all())
        if "collapse_sf" in df.columns:
            checks["structural_sf_le_collapse_sf"] = bool(
                (df["structural_sf"] <= df["collapse_sf"] * (1 + 1e-12)).all())
        checks["voigt_bound_Ex"] = bool((df["Ex"] <= df["A11"] / df["act_thickness"] * (1 + 1e-9)).all()
                                        if "act_thickness" in df.columns else True)
    return checks


def write_dataset_summary(df: pd.DataFrame, results_dir, example_path=None) -> None:
    """Descriptive statistics / category counts of a dataset (+ a 500-row example)."""
    from pathlib import Path
    res = Path(results_dir)
    res.mkdir(parents=True, exist_ok=True)
    df[["n_plies", "thickness", "Vf", "E1", "E2", "N_mag", "Ex", "fi_max", "safety_factor",
        "structural_sf", "buckling_load_factor", "fpf_load", "lpf_load", "max_displacement",
        "act_angle_dev_rms", "act_B_norm"]
       + [c for c in ("collapse_sf", "T_service", "moisture", "n_cracked_plies") if c in df]
       ].describe().to_csv(res / "dataset_summary.csv")
    for col in ("material", "load_type", "source", "governing_mode", "critical_mode"):
        if col in df:
            df[col].value_counts().to_csv(res / f"dataset_{col}.csv")
    if example_path is not None:
        Path(example_path).parent.mkdir(parents=True, exist_ok=True)
        df.sample(min(500, len(df)), random_state=0).to_csv(example_path, index=False,
                                                            float_format="%.6g")
