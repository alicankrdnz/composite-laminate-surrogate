"""Classical ML baselines, metrics and surrogate-vs-CLT validation."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor

from .preprocessing import (BUCKLING_CAP, SCALAR_TARGETS, Preprocessor, _fwd, derive_structural,
                            target_values)


# ---------------------------------------------------------------------------
# Baselines (scalar targets; same input information as the networks)
# ---------------------------------------------------------------------------
def make_baselines(seed: int = 0, n_jobs: int = -1) -> Dict[str, object]:
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                               max_features=0.33, n_jobs=n_jobs,
                                               random_state=seed),
        "gradient_boosting": MultiOutputRegressor(
            HistGradientBoostingRegressor(max_iter=600, learning_rate=0.08,
                                          max_leaf_nodes=63, early_stopping=True,
                                          validation_fraction=0.1, n_iter_no_change=30,
                                          random_state=seed), n_jobs=n_jobs),
    }


class BaselineSurrogate:
    """Wraps a fitted scikit-learn regressor with the shared preprocessor."""

    def __init__(self, est, pre: Preprocessor, name: str):
        self.est, self.pre, self.name = est, pre, name

    def predict(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        y = self.est.predict(self.pre.flat_inputs(df))
        res = self.pre.inverse_scalar(y)
        if "buckling_inv" in res:
            derive_structural(res, np.linalg.norm(df[["Nx", "Ny", "Nxy"]].to_numpy(float), axis=1))
        return res


def fit_baselines(pre: Preprocessor, df_train: pd.DataFrame, seed: int = 0,
                  verbose: bool = True) -> Dict[str, BaselineSurrogate]:
    X = pre.flat_inputs(df_train)
    y, _, _ = pre.transform_targets(df_train)
    out = {}
    for name, est in make_baselines(seed).items():
        t0 = time.perf_counter()
        est.fit(X, y)
        if verbose:
            print(f"  [{name}] fitted in {time.perf_counter() - t0:.1f}s")
        out[name] = BaselineSurrogate(est, pre, name)
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, kind: str) -> Dict[str, float]:
    """R2/MAE/RMSE in physical units plus R2 and MAE in transformed space and
    median / 95th-percentile absolute relative error."""
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[ok], yp[ok]
    nz = yt != 0  # relative errors are undefined where the true value is 0
    rel = np.abs(yp[nz] - yt[nz]) / np.abs(yt[nz])
    out = {
        "R2": r2_score(yt, yp),
        "MAE": mean_absolute_error(yt, yp),
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "R2_transformed": r2_score(_fwd(yt, kind), _fwd(yp, kind)),
        "median_rel_err": float(np.median(rel)),
        "p95_rel_err": float(np.percentile(rel, 95)),
    }
    return out


def evaluate_predictions(df: pd.DataFrame, pred: Dict[str, np.ndarray],
                         targets: Optional[List[str]] = None) -> pd.DataFrame:
    """Per-target metrics; physical-unit R2 / MAE / RMSE / relative errors are
    the primary metrics, R2_transformed (log / asinh space) is secondary."""
    kinds = {**SCALAR_TARGETS, **DERIVED_TARGETS}
    computed = ("buckling_inv", "delam_inv")
    targets = targets or [t for t in kinds if t in df.columns or t in computed]
    rows = []
    for t in targets:
        if t not in pred or (t not in df.columns and t not in computed):
            continue
        yt, yp = target_values(df, t), np.asarray(pred[t], float)
        if t in FINITE_ONLY:
            # only rows where the event can occur have a finite critical load; a
            # prediction of "does not occur" (inf) is scored as the cap value
            ok = finite_rows(df, FINITE_ONLY[t])
            cap = BUCKLING_CAP / np.maximum(_n_mag(df), 1e-12) if t.endswith("factor")                 else np.full(len(df), BUCKLING_CAP)
            yt, yp = yt[ok], np.where(np.isfinite(yp), yp, cap)[ok]
        m = regression_metrics(yt, yp, kinds[t])
        rows.append({"target": t, "n": int(len(yt)), **m})
    for mode, col in (("buckling", "buckling_load"), ("delamination", "delamination_load")):
        if col in pred and "governing_mode" in df and (targets is None or col in targets):
            # design-relevant subset: rows whose structural SF is governed by this mode
            gov = df["governing_mode"].to_numpy() == mode
            if gov.any():
                yp = np.asarray(pred[col], float)[gov]
                m = regression_metrics(df[col].to_numpy(float)[gov],
                                       np.where(np.isfinite(yp), yp, BUCKLING_CAP), "log")
                rows.append({"target": f"{col}_governing", "n": int(gov.sum()), **m})
    return pd.DataFrame(rows).set_index("target")


def _n_mag(df: pd.DataFrame) -> np.ndarray:
    return np.linalg.norm(df[["Nx", "Ny", "Nxy"]].to_numpy(float), axis=1)


def finite_rows(df: pd.DataFrame, col: str = "buckling_load") -> np.ndarray:
    """Rows where the event occurs (finite critical load in the ground truth)."""
    v = df[col].to_numpy(float)
    return np.isfinite(v) & (v < BUCKLING_CAP * (1 - 1e-9))


def buckled_rows(df: pd.DataFrame) -> np.ndarray:
    """Rows whose load can buckle the plate (finite N_cr in the ground truth)."""
    return finite_rows(df, "buckling_load")


def ply_metrics(df: pd.DataFrame, pred: Dict[str, np.ndarray], max_plies: int = 24) -> Dict:
    """Ply-level stress metrics and tie-aware critical-ply accuracy.

    Plies with identical orientation carry identical in-plane stresses, so the
    critical ply is ambiguous among them; a prediction counts as correct if the
    predicted ply's *true* strength ratio equals the true minimum (rel. 1e-6).
    """
    out: Dict = {}
    for name in ("s1", "s2", "t12"):
        yt = df[[f"{name}_{i:02d}" for i in range(max_plies)]].to_numpy(float)
        yp = pred[f"ply_{name}"]
        ok = np.isfinite(yt)
        out[f"{name}_R2"] = r2_score(yt[ok], yp[ok])
        out[f"{name}_MAE_MPa"] = mean_absolute_error(yt[ok], yp[ok])
    out.update(critical_ply_metrics(df, pred["critical_ply"], max_plies))
    return out


def critical_ply_metrics(df: pd.DataFrame, k_pred: np.ndarray, max_plies: int = 24) -> Dict:
    """Critical-ply identification quality.

    * ``acc_exact``  - predicted ply has the true minimum strength ratio (ties
      between plies of identical orientation count as correct).
    * ``acc_tol2`` / ``acc_tol5`` - predicted ply's true R is within 2 % / 5 % of
      the true minimum. Orientations whose strength ratios differ by less than
      the material scatter (±3 % here) are physically indistinguishable.
    * ``R_overestimate_*`` - true R(predicted ply) / true R_min - 1 over the
      *wrong* picks: the error in first-ply failure load that a wrong
      critical-ply choice would cause if R were taken from that ply.
    """
    R_true = df[[f"R_{i:02d}" for i in range(max_plies)]].to_numpy(float)
    k_pred = np.asarray(k_pred, int)
    rows = np.arange(len(df))
    r_at_pred = R_true[rows, k_pred]
    r_min = np.nanmin(R_true, axis=1)
    ratio = r_at_pred / r_min
    wrong = ratio > 1 + 1e-6
    # Under hidden ply misalignment / thickness scatter, plies of the same nominal
    # orientation are no longer exact ties: which of them fails first is decided by
    # noise the model cannot see. The fair target is the critical *orientation*.
    ang = df[[f"angle_{i:02d}" for i in range(max_plies)]].to_numpy(float)
    k_true = np.nanargmin(R_true, axis=1)
    orient_ok = np.isclose(ang[rows, k_pred], ang[rows, k_true])
    return {
        "critical_orientation_accuracy": float(np.mean(orient_ok | ~wrong)),
        "critical_ply_accuracy": float(np.mean(~wrong)),
        "critical_ply_acc_tol2": float(np.mean(ratio <= 1.02 * (1 + 1e-6))),
        "critical_ply_acc_tol5": float(np.mean(ratio <= 1.05 * (1 + 1e-6))),
        "R_overestimate_median_wrong": float(np.median(ratio[wrong]) - 1) if wrong.any() else 0.0,
        "R_overestimate_p95_wrong": float(np.percentile(ratio[wrong], 95) - 1) if wrong.any() else 0.0,
    }


def time_function(fn, n_repeat: int = 3) -> float:
    best = np.inf
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


# ---------------------------------------------------------------------------
# Physical-consistency metrics (thesis comparison: data-driven vs. hybrid)
# ---------------------------------------------------------------------------
DERIVED_TARGETS = {"structural_sf": "log", "collapse_sf": "log", "buckling_load": "log",
                   "buckling_load_factor": "log", "delamination_load": "log"}
# evaluated only on rows where the event occurs (the "does not occur" value is not a value)
FINITE_ONLY = {"buckling_load": "buckling_load", "buckling_load_factor": "buckling_load",
               "delamination_load": "delamination_load"}
BUCKLED_ONLY = ("buckling_load", "buckling_load_factor")


def _ply_global_stress(df: pd.DataFrame, s1, s2, t12, max_plies: int):
    """Rotate local ply stresses to laminate axes using the nominal angles."""
    th = np.deg2rad(df[[f"angle_{i:02d}" for i in range(max_plies)]].to_numpy(float))
    m, n = np.cos(th), np.sin(th)
    sx = m * m * s1 + n * n * s2 - 2 * m * n * t12
    sy = n * n * s1 + m * m * s2 + 2 * m * n * t12
    txy = m * n * s1 - m * n * s2 + (m * m - n * n) * t12
    return sx, sy, txy


def equilibrium_error_pct(df: pd.DataFrame, s1, s2, t12, max_plies: int = 24) -> np.ndarray:
    """||sum_k sigma_xy,k t_k - N|| / ||N|| [%] per row (nominal thicknesses)."""
    sx, sy, txy = _ply_global_stress(df, s1, s2, t12, max_plies)
    t = df["t_ply"].to_numpy(float)[:, None]
    Nint = np.stack([np.nansum(sx * t, 1), np.nansum(sy * t, 1), np.nansum(txy * t, 1)], 1)
    N = df[["Nx", "Ny", "Nxy"]].to_numpy(float)
    return 100 * np.linalg.norm(Nint - N, axis=1) / np.maximum(np.linalg.norm(N, axis=1), 1e-12)


def z_symmetry_error(df: pd.DataFrame, s1, s2, t12) -> np.ndarray:
    """Mean |sigma_k - sigma_(n-1-k)| [MPa] over symmetric ply pairs, per row."""
    n = df["n_plies"].to_numpy(int)
    S = np.stack([s1, s2, t12], -1)
    out = np.empty(len(df))
    for i in range(len(df)):
        k = np.arange(n[i] // 2)
        out[i] = np.mean(np.abs(S[i, k] - S[i, n[i] - 1 - k]))
    return out


def _scaled(df: pd.DataFrame, c: float) -> pd.DataFrame:
    d = df.copy()
    for k in ("Nx", "Ny", "Nxy", "N_mag"):
        d[k] = d[k] * c
    return d


def physics_consistency_metrics(df: pd.DataFrame, model, max_plies: int = 24,
                                pred: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, float]:
    """Rates / magnitudes of physical-law violations of a model's predictions.

    lpf_lt_fpf_rate            % rows with predicted LPF < FPF
    voigt_violation_rate       % rows with Ex > A11/h or Ey > A22/h or Gxy > A66/h
    sf_fpf_inconsistency_pct   median |FPF - SF |N|| / FPF   [%]
    equilibrium_error_pct      median ||sum sigma_k t_k - N|| / ||N|| [%] (ply models)
    load_scaling_drift_*_pct   median |y(2N) / y(N) - 1| [%] for quantities that
                               must not depend on the load magnitude
    z_symmetry_error_MPa       median mean |sigma_k - sigma_(n-1-k)| (ply models)
    fi_sf_inconsistency_rate   % rows where fi_max and SF disagree on failure
                               (SF < 1 but fi_max < 1, or SF > 1 but fi_max > 1)
    residual_force_MPa         median ||sum_k sigma_res,k t_k|| / h [MPa] of the
                               learned cure residual stresses (models that have them)
    """
    p = model.predict(df) if pred is None else pred
    p2 = model.predict(_scaled(df, 2.0))
    h = df["thickness"].to_numpy(float)
    N_mag = np.linalg.norm(df[["Nx", "Ny", "Nxy"]].to_numpy(float), axis=1)
    tol = 1 + 1e-6
    out = {
        "lpf_lt_fpf_rate": 100 * float(np.mean(p["lpf_load"] * tol < p["fpf_load"])),
        "voigt_violation_rate": 100 * float(np.mean(
            (p["Ex"] > p["A11"] / h * tol) | (p["Ey"] > p["A22"] / h * tol)
            | (p["Gxy"] > p["A66"] / h * tol))),
        "sf_fpf_inconsistency_pct": 100 * float(np.median(
            np.abs(p["fpf_load"] - p["safety_factor"] * N_mag) / np.maximum(p["fpf_load"], 1e-12))),
        "fi_sf_inconsistency_rate": fi_sf_inconsistency_rate(p["safety_factor"], p["fi_max"]),
    }
    res = model.residual_stress(df) if hasattr(model, "residual_stress") else None
    out["residual_force_MPa"] = (float(np.median(residual_force_MPa(df, res, max_plies)))
                                 if res is not None else np.nan)
    drifts = []
    for k in ("A11", "D11", "fpf_load", "lpf_load"):
        v = 100 * float(np.median(np.abs(p2[k] / p[k] - 1)))
        out[f"load_scaling_drift_{k}_pct"] = v
        drifts.append(v)
    out["load_scaling_drift_pct"] = float(np.max(drifts))
    if "ply_s1" in p:
        s1, s2, t12 = p["ply_s1"], p["ply_s2"], p["ply_t12"]
        out["equilibrium_error_pct"] = float(np.median(equilibrium_error_pct(df, s1, s2, t12,
                                                                             max_plies)))
        out["z_symmetry_error_MPa"] = float(np.median(z_symmetry_error(df, s1, s2, t12)))
    else:
        out["equilibrium_error_pct"] = np.nan
        out["z_symmetry_error_MPa"] = np.nan
    return out


def fi_sf_inconsistency_rate(sf: np.ndarray, fi: np.ndarray, tol: float = 1e-6) -> float:
    """% rows where the failure index and the safety factor disagree on failure."""
    sf, fi = np.asarray(sf, float), np.asarray(fi, float)
    bad = ((sf < 1 - tol) & (fi < 1 - tol)) | ((sf > 1 + tol) & (fi > 1 + tol))
    return 100 * float(np.mean(bad))


def residual_force_MPa(df: pd.DataFrame, res: np.ndarray, max_plies: int = 24) -> np.ndarray:
    """||sum_k sigma_res,k t_k|| / h [MPa] per row (0 for a self-equilibrated field)."""
    n = df["n_plies"].to_numpy(int)
    valid = np.arange(max_plies)[None, :] < n[:, None]
    r = np.where(valid[..., None], res[:, :max_plies], np.nan)
    sx, sy, txy = _ply_global_stress(df, r[..., 0], r[..., 1], r[..., 2], max_plies)
    t = df["t_ply"].to_numpy(float)[:, None]
    F = np.stack([np.nansum(sx * t, 1), np.nansum(sy * t, 1), np.nansum(txy * t, 1)], 1)
    return np.linalg.norm(F, axis=1) / (n * df["t_ply"].to_numpy(float))


def ground_truth_consistency(df: pd.DataFrame, max_plies: int = 24) -> Dict[str, float]:
    """Reference values of the ply-level metrics for the ground truth itself
    (non-zero because hidden specimen thicknesses / angles differ from nominal)."""
    cols = lambda name: df[[f"{name}_{i:02d}" for i in range(max_plies)]].to_numpy(float)
    s1, s2, t12 = cols("s1"), cols("s2"), cols("t12")
    return {"equilibrium_error_pct": float(np.median(equilibrium_error_pct(df, s1, s2, t12,
                                                                          max_plies))),
            "z_symmetry_error_MPa": float(np.median(z_symmetry_error(df, s1, s2, t12))),
            "lpf_lt_fpf_rate": 100 * float(np.mean(df["lpf_load"] < df["fpf_load"] * (1 - 1e-9))),
            "fi_sf_inconsistency_rate": fi_sf_inconsistency_rate(df["safety_factor"], df["fi_max"]),
            "voigt_violation_rate": 100 * float(np.mean(
                df["Ex"] > df["A11"] / df.get("act_thickness", df["thickness"]) * (1 + 1e-6)))}
