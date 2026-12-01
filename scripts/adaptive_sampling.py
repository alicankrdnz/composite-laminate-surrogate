"""Adaptive sampling stage: build a held-out stress test, grow the training set
where the surrogate is weak, fine-tune, and write the augmented dataset.

Usage:
    python scripts/adaptive_sampling.py [--rounds 2] [--budget 6000]
Then retrain everything on the augmented data:
    python scripts/run_pipeline.py --config configs/adaptive.yaml --skip-dataset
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
import yaml  # noqa: E402

from laminate_surrogate.adaptive import (in_training_range, optimizer_candidates,  # noqa: E402
                                         random_design_problem, select_by_error,
                                         stress_metrics)
from laminate_surrogate.config import load_config, resolve  # noqa: E402
from laminate_surrogate.dataset import generate_dataset, label_designs  # noqa: E402
from laminate_surrogate.optimization import surrogate_evaluator  # noqa: E402
from laminate_surrogate.training import Surrogate, TrainConfig, train_member  # noqa: E402

ARCHS = ("mlp", "resmlp", "cnn", "physics")


def label(designs, cfg, start_id):
    for i, d in enumerate(designs):
        d["cfg_id"] = start_id + i
    return label_designs(designs, cfg["dataset"]["criterion"], cfg["dataset"]["max_plies"])


def coupled(cfg, n_configs, seed, start_id, n_load_cases, source):
    d = dict(cfg["dataset"])
    d.pop("split_fractions")
    d.update(n_configs=n_configs, n_load_cases=n_load_cases, stack_mode="coupled",
             start_id=start_id, verbose=False)
    df = generate_dataset(seed=seed, **d)
    df["source"] = source
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--budget", type=int, default=6000, help="new training rows per round")
    ap.add_argument("--problems", type=int, default=30, help="design problems per round")
    ap.add_argument("--coupled", type=int, default=4000, help="coupled candidates per round")
    ap.add_argument("--finetune-epochs", type=int, default=30)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    seed = cfg["seed"]
    sr = tuple(cfg["dataset"]["stress_range"])
    max_plies = cfg["dataset"]["max_plies"]
    out_dir = resolve("results/adaptive")
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = resolve("data/adaptive")
    data_dir.mkdir(parents=True, exist_ok=True)
    model_dir = resolve(cfg["paths"]["models"])

    df0 = pd.read_csv(resolve(cfg["paths"]["dataset"])).copy()
    df0["source"] = "random_v1"
    with open(resolve(cfg["paths"]["splits"])) as f:
        split0 = {k: list(v) for k, v in json.load(f).items()}
    groups0 = set(df0["group"])
    test_groups = set(df0["group"].iloc[split0["test"]])
    val_groups = set(df0["group"].iloc[split0["val"]])
    v1 = {a: Surrogate.load(model_dir / f"{a}.pt") for a in ARCHS}
    log = []

    # ------------------------------------------------ 1. held-out stress test
    st_path = resolve("data/stress_test.csv.gz")
    if st_path.exists():
        stress = pd.read_csv(st_path)
    else:
        t0 = time.perf_counter()
        parts = [coupled(cfg, 1500, seed + 777, 10_000_000, 2, "stress_coupled")]
        rng = np.random.default_rng(seed + 999)
        probs = [random_design_problem(rng, max_plies, sr) for _ in range(12)]
        for a in ("physics", "cnn"):  # designs the v1 optimiser would actually reach
            des = optimizer_candidates(surrogate_evaluator(v1[a]), probs, 80, 50, seed + 999,
                                       extra_loads=0, stress_range=sr, source=f"stress_opt_{a}")
            parts.append(label(des, cfg, 11_000_000 + 100_000 * len(parts)))
        stress = pd.concat(parts, ignore_index=True)
        stress = stress[~stress["group"].isin(groups0) & in_training_range(stress, sr)]
        stress = stress.drop_duplicates(subset=["group", "material", "Nx", "Ny", "Nxy"])
        stress = stress.reset_index(drop=True)
        stress.to_csv(st_path, index=False, float_format="%.8g")
        print(f"stress test: {len(stress)} rows ({stress['source'].value_counts().to_dict()}), "
              f"all layups unseen in v1 data, {time.perf_counter() - t0:.0f}s", flush=True)
    stress_groups = set(stress["group"])
    test0 = df0.iloc[split0["test"]].reset_index(drop=True)
    for a, s in v1.items():
        for name, d in (("stress_test", stress), ("original_test", test0)):
            log.append({"stage": "v1", "model": a, "set": name,
                        **stress_metrics(d, s.predict(d), max_plies)})
    pd.DataFrame(log).to_csv(out_dir / "adaptive_log.csv", index=False)
    print(pd.DataFrame(log).round(2).to_string(index=False), flush=True)

    # ------------------------------------------------ 2. adaptive rounds
    added = []
    ckpt = model_dir / "physics.pt"
    tc = cfg["training"]
    for r in range(1, args.rounds + 1):
        t0 = time.perf_counter()
        sur = Surrogate.load(ckpt)
        rng = np.random.default_rng(seed + 100 * r)
        probs = [random_design_problem(rng, max_plies, sr) for _ in range(args.problems)]
        des = optimizer_candidates(surrogate_evaluator(sur), probs, 100, 60, seed + 100 * r,
                                   extra_loads=1, stress_range=sr, source=f"adaptive_opt_r{r}")
        cand = pd.concat([label(des, cfg, 20_000_000 + 1_000_000 * r),
                          coupled(cfg, args.coupled, seed + 100 * r, 30_000_000 + 1_000_000 * r,
                                  1, f"adaptive_coupled_r{r}")], ignore_index=True)
        cand = cand[~cand["group"].isin(test_groups | stress_groups)
                    & in_training_range(cand, sr)].reset_index(drop=True)
        pred = sur.predict(cand)
        sel = select_by_error(cand, pred, args.budget, rng)
        new = cand.iloc[sel].reset_index(drop=True)
        added.append(new)
        print(f"\nround {r}: {len(cand)} CLT-labelled candidates -> {len(new)} added "
              f"({new['source'].value_counts().to_dict()}), "
              f"candidate SF median err {100 * np.median(np.abs(pred['safety_factor'] / cand['safety_factor'] - 1)):.2f}%",
              flush=True)

        # augmented dataset: v1 rows keep their split; new groups go 85/15 train/val
        aug = pd.concat([df0] + added, ignore_index=True)
        split = {k: list(v) for k, v in split0.items()}
        grng = np.random.default_rng(seed + r)
        new_val = {g for g in sorted(set(aug["group"].iloc[len(df0):]) - groups0)
                   if grng.random() < 0.15}
        for i in range(len(df0), len(aug)):
            g = aug["group"].iat[i]
            split["val" if (g in val_groups or g in new_val) else "train"].append(i)
        ds_path = data_dir / f"dataset_r{r}.csv.gz"
        sp_path = data_dir / f"splits_r{r}.json"
        aug.to_csv(ds_path, index=False, float_format="%.8g")
        with open(sp_path, "w") as f:
            json.dump(split, f)

        # fine-tune the physics-informed ensemble (warm start, v1 preprocessor)
        n_mem = int(tc.get("ensemble_size", 3))
        jobs = []
        for m in range(n_mem):
            c = TrainConfig(arch="physics", epochs=args.finetune_epochs, batch_size=tc["batch_size"],
                            lr=5e-4, weight_decay=tc["weight_decay"],
                            ply_loss_weight=tc["ply_loss_weight"],
                            crit_loss_weight=tc.get("crit_loss_weight", 0.1),
                            crit_weight_beta=tc.get("crit_weight_beta", 4.0),
                            crit_weight_tau=tc.get("crit_weight_tau", 0.05), patience=10,
                            seed=seed + 1000 * m + r, model_kwargs=tc["model_kwargs"]["physics"],
                            threads=max(1, (os.cpu_count() or 2) // n_mem))
            jobs.append({"cfg": asdict(c), "dataset": str(ds_path), "splits": str(sp_path),
                         "max_plies": max_plies, "init_checkpoint": str(ckpt), "member": m,
                         "verbose": False, "tag": f"physics ft r{r} m{m}"})
        with ProcessPoolExecutor(max_workers=n_mem) as ex:
            res = list(ex.map(train_member, jobs))
        import torch
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        ck["members"] = [sd for _, _, sd, _ in sorted(res, key=lambda x: x[1])]
        ckpt = resolve(f"models/adaptive/physics_r{r}.pt")
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ck, ckpt)
        sur = Surrogate.load(ckpt)
        for name, d in (("stress_test", stress), ("original_test", test0)):
            log.append({"stage": f"round {r} (fine-tuned)", "model": "physics", "set": name,
                        **stress_metrics(d, sur.predict(d), max_plies)})
        pd.DataFrame(log).to_csv(out_dir / "adaptive_log.csv", index=False)
        print(pd.DataFrame(log[-2:]).round(2).to_string(index=False),
              f"\nround {r} took {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    # ------------------------------------------------ 3. final augmented data
    final_ds, final_sp = resolve("data/laminate_dataset_v2.csv.gz"), resolve("data/splits_v2.json")
    os.replace(ds_path, final_ds)
    os.replace(sp_path, final_sp)
    acfg = load_config(args.config)
    acfg.pop("_config_path", None)
    acfg["paths"]["dataset"] = "data/laminate_dataset_v2.csv.gz"
    acfg["paths"]["splits"] = "data/splits_v2.json"
    acfg["paths"]["stress_test"] = "data/stress_test.csv.gz"
    with open(resolve("configs/adaptive.yaml"), "w") as f:
        f.write("# Default configuration retrained on the adaptively augmented dataset\n"
                "# (written by scripts/adaptive_sampling.py)\n")
        yaml.safe_dump(acfg, f, sort_keys=False)
    n_new = sum(len(a) for a in added)
    print(f"\naugmented dataset: {len(df0)} + {n_new} rows -> {final_ds}")


if __name__ == "__main__":
    main()
