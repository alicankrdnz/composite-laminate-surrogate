"""Targeted adaptive sampling for one design problem (the thesis optimisation).

General adaptive sampling (``adaptive_sampling.py``) attacks random design
problems. The surrogate can still rank designs wrongly in the narrow region a
particular optimisation explores. This script spends a fixed budget of solver
labels on exactly that region and fine-tunes every surrogate ensemble:

1. candidates = final NSGA-II populations of the current best surrogate on the
   problem in ``optimization`` and on load/requirement variants of it, plus
   random layups of the problem's design space under design-like loads
   (the region the surrogate under-rates), at the problem's environment
2. label all candidates with the ground truth (manufactured specimen), drop
   held-out test / stress-test layups, keep the worst-predicted 70 % and a
   random 30 % of the budget
3. dataset v_next = previous dataset + selected rows (new layups 85/15 train/val,
   test rows untouched); every architecture's ensemble is fine-tuned from its
   checkpoint (same preprocessor); old models are kept in ``models/<tag>/``

Usage:
    python scripts/targeted_sampling.py --config configs/thesis.yaml
Input: ``--source-dataset`` (default v5, the output of adaptive_sampling.py),
output: v6; the models in ``paths.models`` must be the ones trained on v5.
Then evaluate with the new paths (configs/thesis.yaml points to v6):
    python scripts/train_and_evaluate.py --config configs/thesis.yaml --eval-only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from laminate_surrogate.adaptive import (in_training_range, optimizer_candidates,  # noqa: E402
                                         select_by_error)
from laminate_surrogate.config import load_config, resolve  # noqa: E402
from laminate_surrogate.dataset import label_designs, validate_dataset  # noqa: E402
from laminate_surrogate.laminate import stacking_signature  # noqa: E402
from laminate_surrogate.materials import Environment, get_material  # noqa: E402
from laminate_surrogate.optimization import DesignProblem, surrogate_evaluator  # noqa: E402
from laminate_surrogate.training import (Surrogate, TrainConfig, append_history,  # noqa: E402
                                         train_member)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptive_sampling import settings_of  # noqa: E402


def base_problem(cfg, max_plies):
    oc = cfg["optimization"]
    return DesignProblem(
        material=get_material(oc["material"]), N=oc["load"],
        allowed_angles=oc["allowed_angles"], min_plies=oc["min_plies"],
        max_plies=min(oc["max_plies"], max_plies), max_thickness=oc["max_thickness"],
        max_displacement=oc["max_displacement"], min_safety_factor=oc["min_safety_factor"],
        stiffness_metric=oc["stiffness_metric"], surrogate_margin=oc["surrogate_margin"],
        balanced=oc.get("balanced", False),
        training_stress_range=tuple(cfg["dataset"]["stress_range"]))


def variants(base: DesignProblem, n: int, rng) -> list:
    """The problem itself plus ``n - 1`` neighbours (load scaled 0.7-1.3 and
    rotated in (Nx, Ny, Nxy) space by a few degrees, SF requirement 1.2-2.0)."""
    out = [base]
    N0 = np.asarray(base.N, float)
    for _ in range(n - 1):
        N = N0 * rng.uniform(0.7, 1.3) + rng.normal(0, 0.15, 3) * np.linalg.norm(N0)
        p = DesignProblem(**{**base.__dict__, "N": N.tolist(),
                             "min_safety_factor": float(rng.uniform(1.2, 2.0))})
        out.append(p)
    return out


def random_layups(base: DesignProblem, n: int, rng, stress_range) -> list:
    """Random symmetric layups of the problem's design space under loads near the
    design load (each layup once)."""
    out, seen = [], set()
    N0 = np.asarray(base.N, float)
    t = base.material.t_ply
    n_hi = min(base.n_half_max, int(base.max_thickness / t / 2))
    n_lo = max(base.n_half_min, int(np.ceil(0.6 * n_hi)))  # light designs are infeasible
    while len(out) < n:
        nh = int(rng.integers(n_lo, n_hi + 1))
        half = [float(a) for a in rng.choice(base.allowed_angles, nh)]
        key = stacking_signature(half)
        if key in seen:
            continue
        seen.add(key)
        N = N0 * rng.uniform(0.8, 1.2) + rng.normal(0, 0.1, 3) * np.linalg.norm(N0)
        s = np.linalg.norm(N) / (2 * nh * t)
        if not stress_range[0] <= s <= stress_range[1]:
            continue
        out.append({"half": half, "material": base.material, "N": N, "load_type": "design",
                    "load_case": 0, "source": "targeted_random"})
    return out


def finetune(cfg, arch, ckpt, ds_path, sp_path, epochs, lr, patience):
    tc = cfg["training"]
    n_mem = int(tc.get("ensemble_size", 3))
    jobs = []
    for m in range(n_mem):
        c = TrainConfig(arch=arch, epochs=epochs, batch_size=tc["batch_size"], lr=lr,
                        weight_decay=tc["weight_decay"], ply_loss_weight=tc["ply_loss_weight"],
                        crit_loss_weight=tc.get("crit_loss_weight", 0.1),
                        crit_weight_beta=tc.get("crit_weight_beta", 4.0),
                        crit_weight_tau=tc.get("crit_weight_tau", 0.05), patience=patience,
                        seed=cfg["seed"] + 1000 * m + 11,
                        model_kwargs=tc["model_kwargs"].get(arch, {}),
                        threads=max(1, (os.cpu_count() or 2) // n_mem))
        jobs.append({"cfg": asdict(c), "dataset": str(ds_path), "splits": str(sp_path),
                     "max_plies": cfg["dataset"]["max_plies"], "verbose": False,
                     "tag": f"{arch} ft m{m}", "init_checkpoint": str(ckpt), "member": m})
    with ProcessPoolExecutor(max_workers=n_mem) as ex:
        res = sorted(ex.map(train_member, jobs), key=lambda x: x[1])
    old = torch.load(ckpt, map_location="cpu", weights_only=True)
    torch.save({"members": [sd for _, _, sd, _ in res], "arch": arch,
                "model_kwargs": old["model_kwargs"], "preprocessor": old["preprocessor"]},
               ckpt)
    hpath = Path(ckpt).with_suffix(".history.json")
    old_h = json.loads(hpath.read_text()) if hpath.exists() else [{}] * len(res)
    with open(hpath, "w") as f:  # keep the full training history, not only this phase
        json.dump([append_history(o, h) for o, (_, _, _, h) in zip(old_h, res)], f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(resolve("configs/thesis.yaml")))
    ap.add_argument("--source-dataset", default="data/laminate_dataset_v5.csv.gz",
                    help="dataset after general adaptive sampling (never the output)")
    ap.add_argument("--source-splits", default="data/splits_v5.json")
    ap.add_argument("--out-dataset", default="data/laminate_dataset_v6.csv.gz")
    ap.add_argument("--out-splits", default="data/splits_v6.json")
    ap.add_argument("--backup-tag", default="v5", help="old models are copied to models/<tag>/")
    ap.add_argument("--budget", type=int, default=3000, help="new rows added")
    ap.add_argument("--variants", type=int, default=12, help="problem + neighbours")
    ap.add_argument("--random", type=int, default=3000, help="random layups of the space")
    ap.add_argument("--finetune-epochs", type=int, default=30)
    ap.add_argument("--archs", nargs="*", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    seed, max_plies = cfg["seed"], cfg["dataset"]["max_plies"]
    sr = tuple(cfg["dataset"]["stress_range"])
    rng = np.random.default_rng(seed + 4242)
    t0 = time.perf_counter()
    out_dir = resolve("results/adaptive")
    out_dir.mkdir(parents=True, exist_ok=True)

    if resolve(args.source_dataset) == resolve(args.out_dataset):
        raise SystemExit("--source-dataset must differ from --out-dataset")
    df = pd.read_csv(resolve(args.source_dataset))
    with open(resolve(args.source_splits)) as f:
        split = json.load(f)
    stress = pd.read_csv(resolve(cfg["paths"]["stress_test"]))
    held_out = set(df["group"].iloc[split["test"]]) | set(stress["group"])
    val_groups, old_groups = set(df["group"].iloc[split["val"]]), set(df["group"])

    model_dir = resolve(cfg["paths"]["models"])
    best = (resolve(cfg["paths"]["results"]) / "best_model.txt").read_text().strip()
    sur = Surrogate.load(model_dir / f"{best}.pt")
    base = base_problem(cfg, sur.pre.max_plies)
    env = Environment()  # the thesis problem is analysed at 21 C, dry

    # ---------------------------------------------- 1. candidates
    probs = variants(base, args.variants, rng)
    des = optimizer_candidates(surrogate_evaluator(sur), probs, 160, 100, seed + 4242,
                               extra_loads=0, stress_range=sr, source="targeted_opt")
    des += random_layups(base, args.random, rng, sr)
    for i, d in enumerate(des):
        d["cfg_id"] = 40_000_000 + i
        d["env"] = env
    print(f"{len(des)} candidates ({args.variants} NSGA-II runs with '{best}' + "
          f"{args.random} random layups), labelling ...", flush=True)
    cand = label_designs(des, cfg["dataset"]["criterion"], max_plies, seed=seed,
                         settings=settings_of(cfg))
    cand = cand[~cand["group"].isin(held_out) & in_training_range(cand, sr)
                & (cand["safety_factor"] > 1e-9)].reset_index(drop=True)
    pred = sur.predict(cand)
    e = np.log(pred["structural_sf"] / cand["structural_sf"].to_numpy())
    sel = select_by_error(cand, pred, args.budget, rng)
    new = cand.iloc[sel].reset_index(drop=True)
    stats = {"n_candidates_labelled": len(des), "n_candidates_valid": len(cand),
             "n_added": len(new), "added_by_source": new["source"].value_counts().to_dict(),
             "candidate_structural_sf_median_abs_err_pct": float(100 * np.median(np.abs(np.expm1(e)))),
             "candidate_structural_sf_mean_log_bias_pct": float(100 * np.expm1(np.mean(e)))}
    for s in ("targeted_opt", "targeted_random"):
        m = cand["source"].to_numpy() == s
        stats[f"{s}_mean_sf_bias_pct"] = float(100 * np.expm1(np.mean(e[m]))) if m.any() else None
    print(json.dumps(stats, indent=1), flush=True)

    # ---------------------------------------------- 2. augmented data
    aug = pd.concat([df, new], ignore_index=True)
    split_new = {k: list(v) for k, v in split.items()}
    grng = np.random.default_rng(seed + 77)
    new_val = {g for g in sorted(set(new["group"]) - old_groups) if grng.random() < 0.15}
    for i in range(len(df), len(aug)):
        g = aug["group"].iat[i]
        split_new["val" if (g in val_groups or g in new_val) else "train"].append(i)
    checks = validate_dataset(aug)
    if not all(checks.values()):
        raise SystemExit(f"validity checks failed: {checks}")
    gs = {k: set(aug["group"].iloc[v]) for k, v in split_new.items()}
    assert not (gs["train"] & gs["test"]) and not (gs["val"] & gs["test"])
    ds_path, sp_path = resolve(args.out_dataset), resolve(args.out_splits)
    aug.to_csv(ds_path, index=False, float_format="%.8g")
    with open(sp_path, "w") as f:
        json.dump(split_new, f)
    print(f"dataset: {len(df)} + {len(new)} rows -> {args.out_dataset}; "
          f"splits {[len(v) for v in split_new.values()]}", flush=True)

    # ---------------------------------------------- 3. fine-tune every ensemble
    bdir = model_dir / args.backup_tag
    bdir.mkdir(parents=True, exist_ok=True)
    archs = args.archs or cfg["training"]["architectures"]
    for arch in archs:
        for ext in (".pt", ".history.json"):
            if not (bdir / f"{arch}{ext}").exists():
                shutil.copy2(model_dir / f"{arch}{ext}", bdir / f"{arch}{ext}")
        t1 = time.perf_counter()
        finetune(cfg, arch, model_dir / f"{arch}.pt", ds_path, sp_path,
                 args.finetune_epochs, 5e-4, 10)
        print(f"fine-tuned {arch} in {(time.perf_counter() - t1) / 60:.1f} min", flush=True)

    # before / after on the candidate pool (in-sample for the added rows)
    sur2 = Surrogate.load(model_dir / f"{best}.pt")
    e2 = np.log(sur2.predict(cand)["structural_sf"] / cand["structural_sf"].to_numpy())
    stats["after_candidate_structural_sf_median_abs_err_pct"] = float(100 * np.median(np.abs(np.expm1(e2))))
    stats["after_candidate_structural_sf_mean_log_bias_pct"] = float(100 * np.expm1(np.mean(e2)))
    stats["runtime_min"] = (time.perf_counter() - t0) / 60
    with open(out_dir / "targeted_sampling.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(f"done in {stats['runtime_min']:.1f} min; update paths.dataset / paths.splits to "
          f"{args.out_dataset} / {args.out_splits} and re-evaluate", flush=True)


if __name__ == "__main__":
    main()
