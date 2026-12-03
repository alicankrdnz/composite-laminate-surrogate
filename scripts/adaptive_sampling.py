"""Adaptive sampling with the thesis-level physics.

The weak spots are searched with a surrogate trained on, and candidates are
labelled with, exactly the ground truth used for the final models (nominal
inputs, hidden manufacturing variability, cure residual stresses, Hashin,
progressive failure, plate buckling, structural safety factor).

1. base data   = the random design set of ``paths.dataset`` (rows with
                 ``source == random_v1``) with its leakage-free split
2. round 0     = physics-informed ensemble trained on the base data
3. round r     = NSGA-II runs driven by the current surrogate on random design
                 problems + strongly coupled layups -> CLT labels -> the
                 worst-predicted candidates (70 %) and a random share (30 %)
                 are added (train/val only); the ensemble is fine-tuned
4. output      = augmented dataset + splits (test rows and the held-out stress
                 test are never touched), metrics in results/adaptive/

Usage:
    python scripts/adaptive_sampling.py --config configs/thesis.yaml
Then retrain everything on the augmented data (paths in configs/thesis.yaml):
    python scripts/run_pipeline.py --config configs/thesis.yaml --skip-dataset
"""

from __future__ import annotations

import argparse
import json
import os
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
                                         random_design_problem, select_by_error,
                                         stress_metrics)
from laminate_surrogate.config import load_config, resolve  # noqa: E402
from laminate_surrogate.dataset import (default_settings, generate_dataset,  # noqa: E402
                                        label_designs, validate_dataset,
                                        write_dataset_summary)
from laminate_surrogate.optimization import surrogate_evaluator  # noqa: E402
from laminate_surrogate.training import Surrogate, TrainConfig, train_member  # noqa: E402

GEN_KEYS = ("allowed_angles", "min_plies", "max_plies", "balanced_fraction", "materials",
            "criterion", "stress_range", "t_range", "scatter", "n_workers", "thermal",
            "buckling_panel", "uncertainty", "tolerances")


def settings_of(cfg):
    d = cfg["dataset"]
    return default_settings(criterion=d["criterion"], thermal=d.get("thermal", True),
                            buckling_panel=d.get("buckling_panel"),
                            uncertainty=d.get("uncertainty", True),
                            tolerances=d.get("tolerances"),
                            environment=d.get("environment", True),
                            delamination=d.get("delamination", True))


def label(designs, cfg, start_id):
    for i, d in enumerate(designs):
        d["cfg_id"] = start_id + i
    return label_designs(designs, cfg["dataset"]["criterion"], cfg["dataset"]["max_plies"],
                         seed=cfg["seed"], settings=settings_of(cfg))


def coupled(cfg, n_configs, seed, start_id, n_load_cases, source):
    d = {k: cfg["dataset"][k] for k in GEN_KEYS if k in cfg["dataset"]}
    df = generate_dataset(n_configs=n_configs, n_load_cases=n_load_cases, seed=seed,
                          stack_mode="coupled", start_id=start_id, verbose=False, **d)
    df["source"] = source
    return df


def train_jobs(cfg, ds_path, sp_path, epochs, lr, patience, tag, init=None):
    tc = cfg["training"]
    n_mem = int(tc.get("ensemble_size", 3))
    jobs = []
    for m in range(n_mem):
        c = TrainConfig(arch="physics", epochs=epochs, batch_size=tc["batch_size"], lr=lr,
                        weight_decay=tc["weight_decay"], ply_loss_weight=tc["ply_loss_weight"],
                        crit_loss_weight=tc.get("crit_loss_weight", 0.1),
                        crit_weight_beta=tc.get("crit_weight_beta", 4.0),
                        crit_weight_tau=tc.get("crit_weight_tau", 0.05), patience=patience,
                        seed=cfg["seed"] + 1000 * m + (0 if init is None else 7),
                        model_kwargs=tc["model_kwargs"]["physics"],
                        threads=max(1, (os.cpu_count() or 2) // n_mem))
        job = {"cfg": asdict(c), "dataset": str(ds_path), "splits": str(sp_path),
               "max_plies": cfg["dataset"]["max_plies"], "verbose": False,
               "tag": f"{tag} m{m}"}
        if init is not None:
            job.update(init_checkpoint=str(init), member=m)
        jobs.append(job)
    with ProcessPoolExecutor(max_workers=n_mem) as ex:
        return sorted(ex.map(train_member, jobs), key=lambda x: x[1])


def save_ensemble(results, cfg, path, pre_state):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"members": [sd for _, _, sd, _ in results], "arch": "physics",
                "model_kwargs": cfg["training"]["model_kwargs"]["physics"],
                "preprocessor": pre_state}, path)
    with open(path.with_suffix(".history.json"), "w") as f:
        json.dump([h for _, _, _, h in results], f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(resolve("configs/thesis.yaml")))
    ap.add_argument("--source", default="data/laminate_dataset_v5_base.csv.gz",
                    help="relabelled design set holding the random base rows")
    ap.add_argument("--source-splits", default="data/splits_v5_base.json")
    ap.add_argument("--out-dataset", default="data/laminate_dataset_v5.csv.gz")
    ap.add_argument("--out-splits", default="data/splits_v5.json")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--budget", type=int, default=6000, help="new training rows per round")
    ap.add_argument("--problems", type=int, default=30, help="design problems per round")
    ap.add_argument("--coupled", type=int, default=4000, help="coupled candidates per round")
    ap.add_argument("--base-epochs", type=int, default=None)
    ap.add_argument("--finetune-epochs", type=int, default=30)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    seed, max_plies = cfg["seed"], cfg["dataset"]["max_plies"]
    sr = tuple(cfg["dataset"]["stress_range"])
    out_dir = resolve("results/adaptive")
    out_dir.mkdir(parents=True, exist_ok=True)
    work = resolve("data/adaptive")
    work.mkdir(parents=True, exist_ok=True)
    mdir = resolve("models/adaptive")
    print("ground truth settings:", json.dumps(settings_of(cfg)), flush=True)

    # ------------------------------------------------ 1. base data and split
    src = pd.read_csv(resolve(args.source))
    with open(resolve(args.source_splits)) as f:
        split_src = json.load(f)
    keep = np.where(src["source"].to_numpy() == "random_v1")[0]
    old_to_new = -np.ones(len(src), int)
    old_to_new[keep] = np.arange(len(keep))
    df0 = src.iloc[keep].reset_index(drop=True)
    split0 = {k: [int(old_to_new[i]) for i in v if old_to_new[i] >= 0]
              for k, v in split_src.items()}
    assert len(split0["test"]) == len(split_src["test"]), "test rows must all be random_v1"
    test_groups = set(df0["group"].iloc[split0["test"]])
    val_groups = set(df0["group"].iloc[split0["val"]])
    groups0 = set(df0["group"])
    stress = pd.read_csv(resolve(cfg["paths"]["stress_test"]))
    stress_groups = set(stress["group"])
    test0 = df0.iloc[split0["test"]].reset_index(drop=True)
    ds_path, sp_path = work / "dataset_r0.csv.gz", work / "splits_r0.json"
    df0.to_csv(ds_path, index=False, float_format="%.8g")
    with open(sp_path, "w") as f:
        json.dump(split0, f)
    print(f"base: {len(df0)} random rows (removed {len(src) - len(df0)} old adaptive rows); "
          f"split {[len(v) for v in split0.values()]}; stress test {len(stress)} rows", flush=True)

    # ------------------------------------------------ 2. round 0 model
    log = []
    t0 = time.perf_counter()
    tc = cfg["training"]
    res = train_jobs(cfg, ds_path, sp_path, args.base_epochs or tc["epochs"], tc["lr"],
                     tc["patience"], "physics r0")
    from laminate_surrogate.preprocessing import Preprocessor
    pre0 = Preprocessor(max_plies=max_plies).fit(df0.iloc[split0["train"]].reset_index(drop=True))
    ckpt = mdir / "physics_r0.pt"
    save_ensemble(res, cfg, ckpt, pre0.state_dict())
    sur = Surrogate.load(ckpt)
    for name, d in (("stress_test", stress), ("original_test", test0)):
        log.append({"stage": "round 0 (random data)", "model": "physics", "set": name,
                    "n_train_rows": len(split0["train"]),
                    **stress_metrics(d, sur.predict(d), max_plies)})
    pd.DataFrame(log).to_csv(out_dir / "adaptive_log.csv", index=False)
    print(pd.DataFrame(log).round(2).to_string(index=False),
          f"\nround 0 took {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    # ------------------------------------------------ 3. adaptive rounds
    added, split = [], {k: list(v) for k, v in split0.items()}
    for r in range(1, args.rounds + 1):
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed + 100 * r)
        probs = [random_design_problem(rng, max_plies, sr) for _ in range(args.problems)]
        des = optimizer_candidates(surrogate_evaluator(sur), probs, 100, 60, seed + 100 * r,
                                   extra_loads=1, stress_range=sr, source=f"adaptive_opt_r{r}")
        cand = pd.concat([label(des, cfg, 20_000_000 + 1_000_000 * r),
                          coupled(cfg, args.coupled, seed + 100 * r, 30_000_000 + 1_000_000 * r,
                                  1, f"adaptive_coupled_r{r}")], ignore_index=True)
        # drop held-out layups, out-of-range loads and specimens already cracked by
        # the cure residual stresses alone (SF = 0, removed from all datasets)
        cand = cand[~cand["group"].isin(test_groups | stress_groups)
                    & in_training_range(cand, sr)
                    & (cand["safety_factor"] > 1e-9)].reset_index(drop=True)
        pred = sur.predict(cand)
        sel = select_by_error(cand, pred, args.budget, rng)
        new = cand.iloc[sel].reset_index(drop=True)
        added.append(new)
        e = np.abs(pred["structural_sf"] / cand["structural_sf"].to_numpy() - 1)
        print(f"\nround {r}: {len(cand)} CLT-labelled candidates -> {len(new)} added "
              f"({new['source'].value_counts().to_dict()}), candidate structural SF median "
              f"error {100 * np.median(e):.2f}%", flush=True)

        # random rows keep their split; new groups go 85/15 train/val
        aug = pd.concat([df0] + added, ignore_index=True)
        split = {k: list(v) for k, v in split0.items()}
        grng = np.random.default_rng(seed + r)
        new_val = {g for g in sorted(set(aug["group"].iloc[len(df0):]) - groups0)
                   if grng.random() < 0.15}
        for i in range(len(df0), len(aug)):
            g = aug["group"].iat[i]
            split["val" if (g in val_groups or g in new_val) else "train"].append(i)
        ds_path, sp_path = work / f"dataset_r{r}.csv.gz", work / f"splits_r{r}.json"
        aug.to_csv(ds_path, index=False, float_format="%.8g")
        with open(sp_path, "w") as f:
            json.dump(split, f)

        # fine-tune the ensemble (warm start, round-0 preprocessor)
        res = train_jobs(cfg, ds_path, sp_path, args.finetune_epochs, 5e-4, 10,
                         f"physics ft r{r}", init=ckpt)
        ckpt = mdir / f"physics_r{r}.pt"
        save_ensemble(res, cfg, ckpt, pre0.state_dict())
        sur = Surrogate.load(ckpt)
        for name, d in (("stress_test", stress), ("original_test", test0)):
            log.append({"stage": f"round {r} (fine-tuned)", "model": "physics", "set": name,
                        "n_train_rows": len(split["train"]),
                        **stress_metrics(d, sur.predict(d), max_plies)})
        pd.DataFrame(log).to_csv(out_dir / "adaptive_log.csv", index=False)
        print(pd.DataFrame(log[-2:]).round(2).to_string(index=False),
              f"\nround {r} took {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    # ------------------------------------------------ 4. final augmented data
    aug = pd.concat([df0] + added, ignore_index=True)
    checks = validate_dataset(aug)
    print("validity checks:", checks, flush=True)
    if not all(checks.values()):
        raise SystemExit("validity checks failed")
    g = {k: set(aug["group"].iloc[v]) for k, v in split.items()}
    assert not (g["train"] & g["test"]) and not (g["val"] & g["test"])
    assert not (set(aug["group"]) - groups0) & (test_groups | stress_groups)
    aug.to_csv(resolve(args.out_dataset), index=False, float_format="%.8g")
    with open(resolve(args.out_splits), "w") as f:
        json.dump(split, f)
    write_dataset_summary(aug, resolve(cfg["paths"]["results"]),
                          resolve(cfg["paths"]["example_dataset"]))
    print(f"\naugmented dataset: {len(df0)} + {sum(len(a) for a in added)} rows -> "
          f"{args.out_dataset}; splits {[len(v) for v in split.values()]}", flush=True)


if __name__ == "__main__":
    main()
