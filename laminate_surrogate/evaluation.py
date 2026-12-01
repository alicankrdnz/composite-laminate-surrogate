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

from .preprocessing import SCALAR_TARGETS, Preprocessor, _fwd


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
        return self.pre.inverse_scalar(y)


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
    rel = np.abs(yp - yt) / np.maximum(np.abs(yt), 1e-12)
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
    targets = targets or list(SCALAR_TARGETS)
    rows = []
    for t in targets:
        if t not in pred:
            continue
        m = regression_metrics(df[t].to_numpy(float), pred[t], SCALAR_TARGETS[t])
        rows.append({"target": t, **m})
    return pd.DataFrame(rows).set_index("target")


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
    r_at_pred = R_true[np.arange(len(df)), np.asarray(k_pred, int)]
    r_min = np.nanmin(R_true, axis=1)
    ratio = r_at_pred / r_min
    wrong = ratio > 1 + 1e-6
    return {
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
