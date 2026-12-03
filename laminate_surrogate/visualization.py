"""Engineering visualisations (Matplotlib).

Plots that show surrogate output are labelled "surrogate" and those showing
solver output are labelled "CLT (ground truth)" so the two are never confused.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import cm, colors  # noqa: E402

from .laminate import Laminate  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 9})

MODEL_COLORS = {"mlp": "#1f77b4", "resmlp": "#2ca02c", "cnn": "#d62728", "physics": "#9467bd",
                "linear_regression": "#7f7f7f", "random_forest": "#8c564b",
                "gradient_boosting": "#ff7f0e"}


def _save(fig, path: Optional[Path]):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_stacking_sequence(lam: Laminate, ax=None, path=None, title: Optional[str] = None):
    """Cross-section of the laminate with each ply coloured by angle and a
    short fibre-direction glyph."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.5, 0.25 * lam.n_plies + 1.5))
    norm = colors.Normalize(-90, 90)
    cmap = plt.get_cmap("twilight_shifted")
    for k, (a, z0, z1) in enumerate(zip(lam.angles, lam.z[:-1], lam.z[1:])):
        ax.add_patch(plt.Rectangle((0, z0), 1, z1 - z0, color=cmap(norm(a)), ec="k", lw=0.4))
        zc = 0.5 * (z0 + z1)
        dx = 0.08 * np.cos(np.deg2rad(a))
        dz = 0.4 * (z1 - z0) * np.sin(np.deg2rad(a))
        ax.plot([1.15 - dx, 1.15 + dx], [zc - dz, zc + dz], "k-", lw=1.2)
        ax.text(1.3, zc, f"{k}: {a:+.0f}°", va="center", fontsize=7)
    ax.set_xlim(0, 1.6)
    ax.set_ylim(lam.z[0], lam.z[-1])
    ax.set_xticks([])
    ax.set_ylabel("z [mm]")
    ax.grid(False)
    ax.set_title(title or f"{lam.stacking_string()}  ({lam.material.name})", fontsize=8)
    return _save(ax.figure, path) if own else ax


def plot_ply_stresses(lam: Laminate, stress_true: np.ndarray,
                      stress_pred: Optional[np.ndarray] = None, path=None,
                      title: str = ""):
    """Through-thickness ply stresses σ1, σ2, τ12 (CLT vs surrogate)."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 0.18 * lam.n_plies + 2.6), sharey=True)
    k = np.arange(lam.n_plies)
    for c, (ax, lab) in enumerate(zip(axes, ("σ1 [MPa]", "σ2 [MPa]", "τ12 [MPa]"))):
        ax.barh(k, stress_true[:, c], color="0.6", label="CLT (ground truth)")
        if stress_pred is not None:
            ax.plot(stress_pred[: lam.n_plies, c], k, "o", color="#d62728", ms=4,
                    label="surrogate")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel(lab)
    axes[0].set_yticks(k)
    axes[0].set_yticklabels([f"{i}: {a:+.0f}°" for i, a in zip(k, lam.angles)], fontsize=7)
    axes[0].set_ylabel("ply (bottom → top)")
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle(title or lam.stacking_string(), fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def plot_fi_vs_load(scales: np.ndarray, fi: np.ndarray, lam: Laminate, criterion: str,
                    fpf_scale: Optional[float] = None, path=None, surrogate=None):
    """Failure index of every ply against the load scaling factor (CLT)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    uniq = {}
    for k in range(lam.n_plies):
        key = lam.angles[k]
        if key in uniq:  # same angle -> same curve for in-plane loads
            continue
        uniq[key] = k
        ax.plot(scales, fi[:, k], label=f"{key:+.0f}° plies (CLT)")
    if surrogate is not None:
        ax.plot(surrogate[0], surrogate[1], "k--", lw=1.4, label="max FI (surrogate)")
    ax.axhline(1.0, color="r", ls=":", label="failure (FI = 1)")
    if fpf_scale is not None:
        ax.axvline(fpf_scale, color="r", ls="--", lw=0.8, label=f"FPF λ = {fpf_scale:.2f}")
    ax.set_xlabel("load factor λ (applied load × λ)")
    ax.set_ylabel(f"{criterion} failure index")
    ax.set_title(f"Failure index vs load: {lam.stacking_string()}", fontsize=9)
    ax.legend(fontsize=7)
    return _save(fig, path)


def plot_failure_envelopes(material, envelopes: Dict[str, tuple], path=None):
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, (s1, s2) in envelopes.items():
        ax.plot(s1, s2, label=name)
    ax.set_xlabel("σ1 [MPa]")
    ax.set_ylabel("σ2 [MPa]")
    ax.set_title(f"Lamina failure envelopes (τ12 = 0), {material.name}", fontsize=9)
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_pred_vs_true(y_true: np.ndarray, preds: Dict[str, np.ndarray], label: str,
                      log: bool = True, path=None, symlog: bool = False):
    n = len(preds)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.3), squeeze=False)
    lo = np.nanpercentile(y_true, 0.1)
    hi = np.nanpercentile(y_true, 99.9)
    for ax, (name, yp) in zip(axes[0], preds.items()):
        ax.scatter(y_true, yp, s=2, alpha=0.25, color=MODEL_COLORS.get(name, "C0"),
                   rasterized=True)
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        if symlog:
            ax.set_xscale("symlog", linthresh=0.1)
            ax.set_yscale("symlog", linthresh=0.1)
        elif log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"{label} — CLT (ground truth)")
        ax.set_ylabel(f"{label} — surrogate")
        ax.set_title(name, fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def plot_error_distribution(y_true: np.ndarray, preds: Dict[str, np.ndarray], label: str,
                            path=None):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bins = np.linspace(-30, 30, 121)
    for name, yp in preds.items():
        err = 100 * (yp - y_true) / np.maximum(np.abs(y_true), 1e-12)
        ax.hist(np.clip(err, bins[0], bins[-1]), bins=bins, histtype="step", lw=1.3,
                color=MODEL_COLORS.get(name), label=f"{name} (median |e| "
                f"{np.median(np.abs(err)):.2f}%)")
    ax.set_xlabel(f"relative error in {label} [%] (clipped at ±30%)")
    ax.set_ylabel("count")
    ax.legend(fontsize=7)
    return _save(fig, path)


def plot_loss_curves(histories: Dict[str, Dict], path=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, h in histories.items():
        c = MODEL_COLORS.get(name)
        ax.plot(h["train"], color=c, lw=1, alpha=0.6, label=f"{name} train")
        ax.plot(h["val"], color=c, lw=1.6, ls="--", label=f"{name} validation")
        for s in h.get("finetune_starts", []):  # start of a fine-tuning phase (lr reset)
            ax.axvline(s, color=c, lw=0.8, ls=":", alpha=0.8)
    if any(h.get("finetune_starts") for h in histories.values()):
        ax.plot([], [], color="0.4", lw=0.8, ls=":", label="fine-tuning starts")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (standardised MSE)")
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, path)


def plot_model_comparison(metrics: pd.DataFrame, targets: Sequence[str], path=None,
                          metric: str = "R2_transformed"):
    """Grouped bars of one metric for several models and targets.

    ``metrics`` has columns model, target and the metric.
    """
    models = list(dict.fromkeys(metrics["model"]))
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(targets) * len(models) / 2), 4))
    w = 0.8 / len(models)
    x = np.arange(len(targets))
    for i, m in enumerate(models):
        sub = metrics[metrics["model"] == m].set_index("target").reindex(targets)
        ax.bar(x + i * w - 0.4 + w / 2, sub[metric], w, label=m, color=MODEL_COLORS.get(m))
    ax.set_xticks(x)
    ax.set_xticklabels(targets, rotation=30, ha="right")
    ax.set_ylabel(metric)
    lo = float(np.nanmin(metrics[metrics["target"].isin(targets)][metric]))
    ax.set_ylim(max(min(lo, 0.9) - 0.02, -0.1), 1.005)
    ax.legend(fontsize=7, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.28),
              frameon=False)
    ax.set_title(f"Test-set {metric} (unseen stacking sequences)", fontsize=9)
    return _save(fig, path)


def plot_pareto(df: pd.DataFrame, x: str, y: str, c: Optional[str] = None, path=None,
                xlabel: str = "", ylabel: str = "", clabel: str = "", title: str = "",
                verified: Optional[pd.DataFrame] = None, vx: str = "", vy: str = ""):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sc = ax.scatter(df[x], df[y], c=df[c] if c else None, cmap="viridis", s=28,
                    edgecolor="k", lw=0.3, label="Pareto designs (surrogate)")
    if c:
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label(clabel or c)
    if verified is not None:
        ax.scatter(verified[vx], verified[vy], marker="x", color="r", s=22,
                   label="same designs, CLT verification")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)
    return _save(fig, path)


def plot_speedup(times: Dict[str, float], path=None):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    names = list(times)
    vals = [times[n] for n in names]
    ax.barh(names, vals, color=["0.5" if "CLT" in n else "#d62728" for n in names])
    ax.set_xscale("log")
    ax.set_xlabel("time per design evaluation [µs] (log scale)")
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:,.1f} µs", va="center", fontsize=8)
    ax.set_title("Evaluation cost: CLT solver vs surrogate (batch inference, CPU)", fontsize=9)
    return _save(fig, path)
