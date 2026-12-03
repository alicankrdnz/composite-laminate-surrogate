"""Feature engineering, target transforms and leakage-free data splitting.

Inputs (nominal design values only; no solver output and no hidden specimen
value is ever used as an input feature)
    * Ply sequence tensor (B, L, C): for every ply slot
      cos 2θ, sin 2θ, cos 4θ, sin 4θ, presence mask, normalised mid-plane
      position z/h and relative thickness t/t_ref. Empty slots are zero.
    * Scalar tensor (B, S): lamina properties (log moduli / strengths, ν12,
      Vf, ρ, t_ply; matrix properties conditioned to the service environment),
      hygrothermal data (alpha1, alpha2, service temperature, moisture content,
      free ply strains e1, e2), number of plies,
      nominal thickness and the applied loads
      (N in N/mm and average stresses N/h in MPa).

Targets
    * Scalar targets with monotone transforms (log for positive heavy-tailed
      quantities, asinh for the signed Tsai-Wu index), then standardised.
    * Ply targets (B, L, 4): σ1, σ2, τ12 (asinh(σ/σ_ref)) and log strength
      ratio, standardised per channel, masked on empty slots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PLY_CHANNELS = ("cos2", "sin2", "cos4", "sin4", "mask", "z_rel", "t_rel")
SCALAR_FEATURES = ("log_E1", "log_E2", "log_G12", "nu12", "log_Xt", "log_Xc", "log_Yt",
                   "log_Yc", "log_S", "Vf", "rho", "t_ply", "n_plies", "log_thickness",
                   "alpha1_e6", "alpha2_e6", "T_service", "moisture",
                   "eps1_free_e6", "eps2_free_e6",
                   "Nx", "Ny", "Nxy", "sx_avg", "sy_avg", "sxy_avg", "log_N_mag")

# name -> transform ("log" | "asinh" | "inv" | "none")
SCALAR_TARGETS: Dict[str, str] = {
    "fi_max": "log",
    "safety_factor": "log",
    "fpf_load": "log",
    "lpf_load": "log",
    "Ex": "log", "Ey": "log", "Gxy": "log",
    "A11": "log", "A22": "log", "A66": "log",
    "D11": "log", "D22": "log", "D66": "log",
    "max_abs_strain": "log",
    "max_displacement": "log",
    "buckling_inv": "inv",
    "delam_inv": "inv",
}
# derived (not learned separately): buckling_load = 1 / buckling_inv,
# delamination_load = 1 / delam_inv,
# structural_sf = min(safety_factor, buckling factor, delamination factor),
# collapse_sf = min(post-buckling factor, delamination factor)
BUCKLING_CAP = 1e6  # N/mm, "no buckling" sentinel of analysis.buckling_load
INV_REF = 100.0  # N/mm, scale of the inverse load transforms
PLY_TARGETS = ("s1", "s2", "t12", "R")
STRESS_REF = 50.0  # MPa, scale inside asinh for ply stresses
T_REF = 0.2  # mm


def buckling_inv(buckling_load: np.ndarray) -> np.ndarray:
    """Inverse buckling load 1/N_cr [mm/N]; exactly 0 where the load cannot
    buckle the plate (tension / sentinel ``BUCKLING_CAP``)."""
    b = np.asarray(buckling_load, float)
    return np.where(b >= BUCKLING_CAP * (1 - 1e-9), 0.0, 1.0 / np.maximum(b, 1e-12))


def inverse_load(load: np.ndarray) -> np.ndarray:
    """1/N for a critical load that may be infinite (no delamination)."""
    b = np.asarray(load, float)
    return np.where(np.isfinite(b) & (b < BUCKLING_CAP * (1 - 1e-9)), 1.0 / np.maximum(b, 1e-12), 0.0)


def postbuckling(lam_cr: np.ndarray, lam_mat: np.ndarray) -> np.ndarray:
    """Effective-width ultimate load factor (analysis.postbuckling_factor, vectorised)."""
    lam_cr, lam_mat = np.asarray(lam_cr, float), np.asarray(lam_mat, float)
    return np.where(np.isfinite(lam_cr) & (lam_cr < lam_mat),
                    np.sqrt(np.maximum(lam_cr, 0.0) * lam_mat), lam_mat)


def derive_structural(res: Dict[str, np.ndarray], N_mag: np.ndarray) -> None:
    """Add buckling / delamination loads and factors (inf = does not occur),
    structural_sf, postbuckling_load_factor and collapse_sf to a prediction dict
    in place (consistent with analysis.analyze_laminate by construction)."""
    n = np.maximum(N_mag, 1e-12)
    sf = np.asarray(res["safety_factor"], float)
    with np.errstate(divide="ignore"):
        for key, name in (("buckling_inv", "buckling"), ("delam_inv", "delamination")):
            if key in res:
                q = np.asarray(res[key], float)
                res[f"{name}_load"] = np.where(q > 0, 1.0 / np.maximum(q, 1e-300), np.inf)
                res[f"{name}_load_factor"] = res[f"{name}_load"] / n
    lb = res.get("buckling_load_factor", np.full_like(sf, np.inf))
    ld = res.get("delamination_load_factor", np.full_like(sf, np.inf))
    res["structural_sf"] = np.minimum(np.minimum(sf, lb), ld)
    res["postbuckling_load_factor"] = postbuckling(lb, sf)
    res["collapse_sf"] = np.minimum(res["postbuckling_load_factor"], ld)


derive_buckling = derive_structural  # backwards-compatible name


def target_values(df: pd.DataFrame, name: str) -> np.ndarray:
    """Physical target column (derived columns are computed on the fly)."""
    if name == "buckling_inv" and name not in df.columns:
        return buckling_inv(df["buckling_load"].to_numpy(float))
    if name == "delam_inv" and name not in df.columns:
        return inverse_load(df["delamination_load"].to_numpy(float))
    return df[name].to_numpy(float)


def _fwd(x: np.ndarray, kind: str) -> np.ndarray:
    if kind == "inv":  # log1p(INV_REF / N_cr): 0 = no buckling, ~log for critical plates
        return np.log1p(np.maximum(x, 0.0) * INV_REF)
    if kind == "log":
        return np.log(np.maximum(x, 1e-12))
    if kind == "asinh":
        return np.arcsinh(x)
    return x


def _inv(y: np.ndarray, kind: str) -> np.ndarray:
    if kind == "inv":
        return np.maximum(np.expm1(y), 0.0) / INV_REF
    if kind == "log":
        return np.exp(y)
    if kind == "asinh":
        return np.sinh(y)
    return y


def ply_angles(df: pd.DataFrame, max_plies: int) -> np.ndarray:
    return df[[f"angle_{i:02d}" for i in range(max_plies)]].to_numpy(float)


def build_ply_features(angles: np.ndarray, t_ply: np.ndarray) -> np.ndarray:
    """(B, L) angles in degrees (NaN = empty) -> (B, L, C) ply features."""
    mask = np.isfinite(angles)
    th = np.deg2rad(np.where(mask, angles, 0.0))
    n = mask.sum(1, keepdims=True)
    idx = np.arange(angles.shape[1])[None, :]
    z_rel = np.where(mask, (idx + 0.5) / np.maximum(n, 1) - 0.5, 0.0)  # uniform plies
    t_rel = np.where(mask, np.broadcast_to(t_ply[:, None], angles.shape) / T_REF, 0.0)
    feats = np.stack([np.cos(2 * th), np.sin(2 * th), np.cos(4 * th), np.sin(4 * th),
                      mask.astype(float), z_rel, t_rel], axis=-1)
    return feats * mask[..., None]


_RAW_INPUTS = ("E1", "E2", "G12", "nu12", "Xt", "Xc", "Yt", "Yc", "S", "Vf", "rho", "t_ply",
               "n_plies", "thickness", "alpha1", "alpha2", "T_service", "moisture",
               "eps1_free", "eps2_free", "Nx", "Ny", "Nxy")


def build_scalar_features(df: pd.DataFrame) -> np.ndarray:
    a = df[list(_RAW_INPUTS)].to_numpy(float)
    (E1, E2, G12, nu12, Xt, Xc, Yt, Yc, S, Vf, rho, t, n, h, a1, a2, T, M, e1, e2,
     Nx, Ny, Nxy) = a.T
    N_mag = np.sqrt(Nx ** 2 + Ny ** 2 + Nxy ** 2)
    return np.stack([np.log(E1), np.log(E2), np.log(G12), nu12, np.log(Xt), np.log(Xc),
                     np.log(Yt), np.log(Yc), np.log(S), Vf, rho, t, n, np.log(h),
                     a1 * 1e6, a2 * 1e6, T, M, e1 * 1e6, e2 * 1e6, Nx, Ny, Nxy,
                     Nx / h, Ny / h, Nxy / h, np.log(np.maximum(N_mag, 1e-9))], axis=1)


def build_ply_targets(df: pd.DataFrame, max_plies: int) -> Tuple[np.ndarray, np.ndarray]:
    out = []
    for name in PLY_TARGETS:
        v = df[[f"{name}_{i:02d}" for i in range(max_plies)]].to_numpy(float)
        out.append(np.log(np.maximum(v, 1e-12)) if name == "R" else np.arcsinh(v / STRESS_REF))
    y = np.stack(out, axis=-1)
    mask = np.isfinite(y[..., 0])
    return np.nan_to_num(y), mask


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def group_split(df: pd.DataFrame, fractions=(0.70, 0.15, 0.15), seed: int = 0,
                group_col: str = "group") -> Dict[str, np.ndarray]:
    """Split row indices by stacking-sequence group (no group in two subsets)."""
    groups = df[group_col].to_numpy()
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    # assign whole groups greedily until each subset reaches its row quota
    counts = pd.Series(groups).value_counts()
    n = len(df)
    quotas = np.array(fractions) * n
    assign: Dict[str, int] = {}
    filled = np.zeros(3)
    for g in uniq:
        k = int(np.argmin(filled / quotas))
        assign[g] = k
        filled[k] += counts[g]
    lab = np.array([assign[g] for g in groups])
    return {name: np.where(lab == k)[0] for k, name in enumerate(("train", "val", "test"))}


# ---------------------------------------------------------------------------
# Fitted preprocessor
# ---------------------------------------------------------------------------
@dataclass
class Preprocessor:
    max_plies: int = 24
    target_names: List[str] = field(default_factory=lambda: list(SCALAR_TARGETS))
    x_mean: Optional[np.ndarray] = None
    x_std: Optional[np.ndarray] = None
    y_mean: Optional[np.ndarray] = None
    y_std: Optional[np.ndarray] = None
    p_mean: Optional[np.ndarray] = None
    p_std: Optional[np.ndarray] = None

    # ----------------------------------------------------------- raw arrays
    def raw_inputs(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        ply = build_ply_features(ply_angles(df, self.max_plies), df["t_ply"].to_numpy(float))
        sc = build_scalar_features(df)
        return ply.astype(np.float32), sc

    def raw_targets(self, df: pd.DataFrame) -> np.ndarray:
        return np.stack([_fwd(target_values(df, k), SCALAR_TARGETS[k])
                         for k in self.target_names], axis=1)

    # -------------------------------------------------------------- fitting
    def fit(self, df_train: pd.DataFrame) -> "Preprocessor":
        _, sc = self.raw_inputs(df_train)
        self.x_mean, self.x_std = sc.mean(0), sc.std(0) + 1e-8
        y = self.raw_targets(df_train)
        self.y_mean, self.y_std = y.mean(0), y.std(0) + 1e-8
        p, m = build_ply_targets(df_train, self.max_plies)
        self.p_mean = np.array([p[..., c][m].mean() for c in range(p.shape[-1])])
        self.p_std = np.array([p[..., c][m].std() + 1e-8 for c in range(p.shape[-1])])
        return self

    def transform_inputs(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        ply, sc = self.raw_inputs(df)
        return ply, ((sc - self.x_mean) / self.x_std).astype(np.float32)

    def transform_targets(self, df: pd.DataFrame):
        y = ((self.raw_targets(df) - self.y_mean) / self.y_std).astype(np.float32)
        p, m = build_ply_targets(df, self.max_plies)
        p = ((p - self.p_mean) / self.p_std) * m[..., None]
        return y, p.astype(np.float32), m

    def ply_aux_targets(self, df: pd.DataFrame, beta: float = 4.0, tau: float = 0.05):
        """Auxiliary ply targets for critical-ply learning.

        Returns
        -------
        crit : (B, L) soft one-hot target - uniform over all plies whose strength
               ratio equals the minimum (plies of identical orientation tie).
        w    : (B, L) loss weight 1 + beta * exp(-(ln R - ln R_min) / tau);
               plies within a few percent of the weakest ply get up to
               (1 + beta) times the weight, so accuracy is spent where the
               critical-ply decision is made.
        """
        R = df[[f"R_{i:02d}" for i in range(self.max_plies)]].to_numpy(float)
        valid = np.isfinite(R)
        logR = np.log(np.where(valid, np.maximum(R, 1e-12), np.inf))
        gap = logR - logR.min(axis=1, keepdims=True)
        crit = (valid & (gap <= 1e-6)).astype(np.float32)
        crit /= crit.sum(axis=1, keepdims=True)
        w = np.where(valid, 1.0 + beta * np.exp(-gap / tau), 0.0).astype(np.float32)
        return crit, w

    def flat_inputs(self, df: pd.DataFrame) -> np.ndarray:
        """Flattened inputs for classical ML baselines (same information)."""
        ply, sc = self.transform_inputs(df)
        return np.concatenate([ply.reshape(len(df), -1), sc], axis=1)

    # ------------------------------------------------------------ inversion
    def inverse_scalar(self, y_std: np.ndarray) -> Dict[str, np.ndarray]:
        y = y_std * self.y_std + self.y_mean
        return {k: _inv(y[:, i], SCALAR_TARGETS[k]) for i, k in enumerate(self.target_names)}

    def inverse_ply(self, p_std: np.ndarray) -> Dict[str, np.ndarray]:
        p = p_std * self.p_std + self.p_mean
        return {
            "s1": np.sinh(p[..., 0]) * STRESS_REF,
            "s2": np.sinh(p[..., 1]) * STRESS_REF,
            "t12": np.sinh(p[..., 2]) * STRESS_REF,
            "R": np.exp(p[..., 3]),
        }

    def state_dict(self) -> Dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in self.__dict__.items()}

    @classmethod
    def from_state_dict(cls, d: Dict) -> "Preprocessor":
        obj = cls(max_plies=d["max_plies"], target_names=list(d["target_names"]))
        for k in ("x_mean", "x_std", "y_mean", "y_std", "p_mean", "p_std"):
            setattr(obj, k, np.asarray(d[k], dtype=float))
        return obj
