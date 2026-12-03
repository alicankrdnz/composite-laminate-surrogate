"""Training loop, checkpointing and the ``Surrogate`` inference wrapper."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from .laminate import Laminate
from .materials import Lamina
from .models import build_model, count_parameters
from .preprocessing import (PLY_CHANNELS, PLY_TARGETS, SCALAR_FEATURES, Preprocessor,
                            derive_structural)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


N_PLY_OUT = len(PLY_TARGETS) + 1  # 4 ply targets + 1 critical-ply logit


def model_dims(pre: Preprocessor) -> Dict[str, int]:
    return dict(n_plies=pre.max_plies, c_ply=len(PLY_CHANNELS), c_scalar=len(SCALAR_FEATURES),
                n_scalar_out=len(pre.target_names), n_ply_out=N_PLY_OUT)


@dataclass
class TrainConfig:
    arch: str = "mlp"
    epochs: int = 200
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    ply_loss_weight: float = 0.5
    crit_loss_weight: float = 0.1  # cross-entropy on the critical-ply logits
    crit_weight_beta: float = 4.0  # extra ply-loss weight near the weakest ply
    crit_weight_tau: float = 0.05  # ... within ~tau relative strength ratio
    patience: int = 30
    seed: int = 0
    model_kwargs: Dict = field(default_factory=dict)
    threads: int = 0  # 0 -> torch default


def _tensors(pre: Preprocessor, df: pd.DataFrame, cfg: TrainConfig):
    ply, sc = pre.transform_inputs(df)
    y, p, m = pre.transform_targets(df)
    crit, w = pre.ply_aux_targets(df, cfg.crit_weight_beta, cfg.crit_weight_tau)
    return [torch.from_numpy(a) for a in (ply, sc, y, p, m.astype(np.float32), crit, w)]


def _loss(pred_s, pred_p, y, p, m, crit, w, cfg: TrainConfig):
    """Scalar MSE + weighted, masked ply MSE + critical-ply cross-entropy."""
    ls = ((pred_s - y) ** 2).mean()
    mw = m * w
    lp = (((pred_p[..., :4] - p) ** 2) * mw.unsqueeze(-1)).sum() / (mw.sum() * 4).clamp(min=1)
    logits = pred_p[..., 4].masked_fill(m == 0, -1e9)
    lc = -(crit * torch.log_softmax(logits, dim=1)).sum(1).mean()
    return ls + cfg.ply_loss_weight * lp + cfg.crit_loss_weight * lc, ls, lp, lc


def train_model(cfg: TrainConfig, pre: Preprocessor, df_train: pd.DataFrame,
                df_val: pd.DataFrame, verbose: bool = True, tag: str = "",
                init_state: Optional[Dict] = None):
    """Train one network. Returns (model, history dict).

    ``init_state`` warm-starts from existing weights (fine-tuning); the
    preprocessor must then be the one the weights were trained with.
    """
    set_seed(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    tag = tag or cfg.arch
    tr = _tensors(pre, df_train, cfg)
    va = _tensors(pre, df_val, cfg)
    model = build_model(cfg.arch, model_dims(pre), **cfg.model_kwargs)
    if hasattr(model, "set_stats"):
        model.set_stats(pre)
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=cfg.epochs * int(np.ceil(len(tr[0]) / cfg.batch_size)),
        pct_start=0.1)
    hist: Dict[str, List[float]] = {k: [] for k in
                                    ("train", "val", "val_scalar", "val_ply", "val_crit", "lr")}
    best, best_state, wait = np.inf, None, 0
    n = len(tr[0])
    t0 = time.perf_counter()
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            b = [t[idx] for t in tr]
            ps, pp = model(b[0], b[1])
            loss = _loss(ps, pp, *b[2:], cfg)[0]
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            ps, pp = model(va[0], va[1])
            vl, vs, vp, vc = (t.item() for t in _loss(ps, pp, *va[2:], cfg))
        hist["train"].append(tot / n)
        hist["val"].append(vl)
        hist["val_scalar"].append(vs)
        hist["val_ply"].append(vp)
        hist["val_crit"].append(vc)
        hist["lr"].append(sched.get_last_lr()[0])
        if not np.isfinite(vl):
            raise FloatingPointError(f"[{tag}] non-finite validation loss at epoch {ep}")
        if vl < best - 1e-6:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if verbose and (ep % 10 == 0 or ep == cfg.epochs - 1):
            print(f"  [{tag}] epoch {ep:4d}  train {hist['train'][-1]:.4f}  val {vl:.4f} "
                  f"(scalar {vs:.4f}, ply {vp:.4f}, crit {vc:.3f})  "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
        if wait >= cfg.patience:
            if verbose:
                print(f"  [{tag}] early stop at epoch {ep}", flush=True)
            break
    model.load_state_dict(best_state)
    hist["train_time_s"] = time.perf_counter() - t0
    hist["n_params"] = count_parameters(model)
    hist["best_val"] = best
    return model, hist


def train_member(job: Dict):
    """Process-pool entry point: train one ensemble member from files on disk.

    ``job`` holds dataset / split paths and a TrainConfig dict. Returns
    (arch, seed, state_dict, history).
    """
    cfg = TrainConfig(**job["cfg"])
    df = pd.read_csv(job["dataset"])
    with open(job["splits"]) as f:
        split = json.load(f)
    d_tr = df.iloc[split["train"]].reset_index(drop=True)
    d_va = df.iloc[split["val"]].reset_index(drop=True)
    init_state = None
    if job.get("init_checkpoint"):  # fine-tune member ``member`` of an ensemble
        ck = torch.load(job["init_checkpoint"], map_location="cpu", weights_only=True)
        pre = Preprocessor.from_state_dict(ck["preprocessor"])
        init_state = ck["members"][job.get("member", 0)]
    else:
        pre = Preprocessor(max_plies=job["max_plies"]).fit(d_tr)
    model, hist = train_model(cfg, pre, d_tr, d_va, verbose=job.get("verbose", True),
                              tag=job.get("tag", f"{cfg.arch} seed {cfg.seed}"),
                              init_state=init_state)
    return cfg.arch, cfg.seed, model.state_dict(), hist


# ---------------------------------------------------------------------------
# Persistence & inference
# ---------------------------------------------------------------------------
PER_EPOCH_KEYS = ("train", "val", "val_scalar", "val_ply", "val_crit", "lr")


def append_history(old: Dict, new: Dict) -> Dict:
    """History of a fine-tuning run appended to the history it started from.

    Per-epoch curves are concatenated, ``train_time_s`` is summed and the epoch
    at which each fine-tuning phase starts is recorded in ``finetune_starts``,
    so loss plots and training-time tables show the whole training, not only
    the last fine-tuning phase.
    """
    out = dict(new)
    for k in PER_EPOCH_KEYS:
        if k in old and k in new:
            out[k] = list(old[k]) + list(new[k])
    out["train_time_s"] = float(old.get("train_time_s", 0.0)) + float(new.get("train_time_s", 0.0))
    out["finetune_starts"] = list(old.get("finetune_starts", [])) + [len(old.get("train", []))]
    return out


def save_surrogate(path: Path, members: Sequence[nn.Module], cfg: TrainConfig,
                   pre: Preprocessor, histories: Sequence[Dict]) -> None:
    """Save an ensemble (one or more members of the same architecture)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"members": [m.state_dict() for m in members], "arch": cfg.arch,
                "model_kwargs": cfg.model_kwargs, "preprocessor": pre.state_dict()}, path)
    with open(path.with_suffix(".history.json"), "w") as f:
        json.dump(list(histories), f)


class Surrogate:
    """Trained surrogate (ensemble of one or more networks) + its preprocessor.

    Ensemble members are averaged in the standardised output space.
    Predictions are **surrogate estimates**, not verified simulation results;
    use :func:`laminate_surrogate.analysis.analyze_laminate` to verify.
    """

    def __init__(self, models, pre: Preprocessor, arch: str = ""):
        models = models if isinstance(models, (list, tuple)) else [models]
        self.models = [m.eval() for m in models]
        self.pre = pre
        self.arch = arch

    @property
    def model(self) -> nn.Module:
        return self.models[0]

    def residual_stress(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        """Learned cure residual ply stresses (B, L, 3) [MPa] of the hybrid
        model (ensemble mean), None for models without explicit residual stress."""
        if not hasattr(self.models[0], "physics"):
            return None
        ply, sc = self.pre.transform_inputs(df)
        with torch.no_grad():
            a, b = torch.from_numpy(ply), torch.from_numpy(sc)
            r = torch.stack([m.physics(a, b)["ply_stress_residual"] for m in self.models])
        return r.mean(0).numpy()

    @classmethod
    def load(cls, path) -> "Surrogate":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        pre = Preprocessor.from_state_dict(ck["preprocessor"])
        states = ck["members"] if "members" in ck else [ck["state_dict"]]
        models = []
        for sd in states:
            m = build_model(ck["arch"], model_dims(pre), **ck["model_kwargs"])
            m.load_state_dict(sd)
            models.append(m)
        return cls(models, pre, ck["arch"])

    def predict_members(self, df: pd.DataFrame, batch_size: int = 8192) -> List[Dict[str, np.ndarray]]:
        """Predictions of every ensemble member separately (for the ensemble spread)."""
        return [Surrogate([m], self.pre, self.arch).predict(df, batch_size) for m in self.models]

    def log_spread(self, df: pd.DataFrame, keys: Sequence[str],
                   batch_size: int = 8192) -> Dict[str, np.ndarray]:
        """Sample standard deviation of log(prediction) over the ensemble members
        (epistemic-uncertainty proxy, 0 for a single network)."""
        if len(self.models) < 2:
            return {k: np.zeros(len(df)) for k in keys}
        mem = self.predict_members(df, batch_size)
        out = {}
        for k in keys:
            L = np.log(np.clip(np.stack([p[k] for p in mem]), 1e-300, None))
            s = L.std(0, ddof=1)
            out[k] = np.where(np.isfinite(s), s, 0.0)
        return out

    @torch.no_grad()
    def predict(self, df: pd.DataFrame, batch_size: int = 8192) -> Dict[str, np.ndarray]:
        """Predict all targets for rows of ``df`` (only input columns are used)."""
        ply, sc = self.pre.transform_inputs(df)
        outs_s, outs_p, outs_k = [], [], []
        for i in range(0, len(df), batch_size):
            a = torch.from_numpy(ply[i:i + batch_size])
            b = torch.from_numpy(sc[i:i + batch_size])
            preds = [m(a, b) for m in self.models]
            outs_s.append(torch.stack([p[0] for p in preds]).mean(0).numpy())
            outs_p.append(torch.stack([p[1] for p in preds]).mean(0).numpy())
            if all(getattr(m, "last_fi_k", None) is not None for m in self.models):
                outs_k.append(torch.stack([m.last_fi_k for m in self.models]).mean(0).numpy())
        ys, yp = np.concatenate(outs_s), np.concatenate(outs_p)
        res = self.pre.inverse_scalar(ys)
        if outs_k:  # ensemble: same fi = SF^-k relation as every member (mean k, mean log SF)
            res["fi_max"] = np.exp(-np.concatenate(outs_k) * np.log(res["safety_factor"]))
        ply_pred = self.pre.inverse_ply(yp[..., :4])
        n_plies = df["n_plies"].to_numpy(int)
        valid = np.arange(self.pre.max_plies)[None, :] < n_plies[:, None]
        for k, v in ply_pred.items():
            res[f"ply_{k}"] = np.where(valid, v, np.nan)
        N_mag = np.sqrt(df["Nx"].to_numpy(float) ** 2 + df["Ny"].to_numpy(float) ** 2
                        + df["Nxy"].to_numpy(float) ** 2)
        if "buckling_inv" in res:  # derived, consistent by construction
            derive_structural(res, N_mag)
        res["critical_ply"] = np.argmax(np.where(valid, yp[..., 4], -np.inf), axis=1)
        res["critical_ply_from_R"] = np.argmin(np.where(valid, ply_pred["R"], np.inf), axis=1)
        res["ply_min_R"] = np.min(np.where(valid, ply_pred["R"], np.inf), axis=1)
        return res


def design_frame(laminates: Sequence[Laminate], N: Sequence[float],
                 max_plies: int = 24, env=None) -> pd.DataFrame:
    """Input-only DataFrame for a list of laminates (dry reference material)
    under one load case at the service environment ``env`` (default 21 C dry)."""
    from .materials import design_inputs
    rows = []
    N = np.asarray(N, float)
    for lam in laminates:
        m: Lamina = lam.material
        r = design_inputs(m, env)
        r["t_ply"] = float(lam.thicknesses[0])
        r["n_plies"] = lam.n_plies
        r["thickness"] = lam.thickness
        r["Nx"], r["Ny"], r["Nxy"] = N
        r["N_mag"] = float(np.linalg.norm(N))
        ang = np.full(max_plies, np.nan)
        ang[: lam.n_plies] = lam.angles
        for i in range(max_plies):
            r[f"angle_{i:02d}"] = ang[i]
        rows.append(r)
    return pd.DataFrame(rows)
