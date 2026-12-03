"""Dataset, preprocessing, model and optimiser tests (fast)."""

import numpy as np
import torch

from laminate_surrogate import clt
from laminate_surrogate.dataset import generate_dataset, validate_dataset
from laminate_surrogate.laminate import LaminateGenerator, random_half_stack, symmetric
from laminate_surrogate.materials import get_material
from laminate_surrogate.models import ARCHITECTURES, PhysicsInformedSurrogate
from laminate_surrogate.optimization import (NSGA2, DesignProblem, NSGA2Config, clt_evaluator,
                                             crowding_distance, non_dominated_sort)
from laminate_surrogate.preprocessing import (PLY_CHANNELS, SCALAR_FEATURES, Preprocessor,
                                              group_split)
from laminate_surrogate.training import N_PLY_OUT, append_history, model_dims


def _small():
    return generate_dataset(n_configs=60, n_load_cases=3, seed=3, n_workers=1, verbose=False)


def test_dataset_valid_and_reproducible():
    a, b = _small(), _small()
    assert all(validate_dataset(a).values())
    assert a.drop(columns=["group"]).equals(b.drop(columns=["group"]))


def test_group_split_has_no_leakage():
    df = _small()
    s = group_split(df, seed=0)
    g = {k: set(df["group"].iloc[v]) for k, v in s.items()}
    assert not g["train"] & g["test"] and not g["train"] & g["val"] and not g["val"] & g["test"]
    assert sum(len(v) for v in s.values()) == len(df)


def test_balanced_generator_gives_zero_shear_coupling():
    rng = np.random.default_rng(0)
    m = get_material("IM7/8552")
    for _ in range(20):
        half = random_half_stack(rng, int(rng.integers(2, 10)), balanced=True)
        lam = symmetric(half, m)
        A = clt.abd_matrices(lam).A
        assert lam.is_symmetric() and lam.is_balanced()
        assert abs(A[0, 2]) < 1e-8 * A[0, 0]
    lam = LaminateGenerator().sample(rng, m)
    assert lam.n_plies % 2 == 0 and lam.is_symmetric()


def test_preprocessor_round_trip_and_models():
    df = _small()
    pre = Preprocessor(max_plies=24).fit(df)
    y, p, m = pre.transform_targets(df)
    back = pre.inverse_scalar(y)
    assert np.allclose(back["fpf_load"], df["fpf_load"], rtol=1e-5)
    ply, sc = pre.transform_inputs(df)
    assert ply.shape == (len(df), 24, len(PLY_CHANNELS)) and sc.shape[1] == len(SCALAR_FEATURES)
    for name, cls in ARCHITECTURES.items():
        model = cls(**model_dims(pre))
        if hasattr(model, "set_stats"):
            model.set_stats(pre)
        ys, yp = model(torch.from_numpy(ply[:5]), torch.from_numpy(sc[:5]))
        assert ys.shape == (5, y.shape[1]) and yp.shape == (5, 24, N_PLY_OUT), name
        assert torch.isfinite(ys).all() and torch.isfinite(yp).all(), name


def test_critical_ply_aux_targets_spread_over_ties():
    df = _small()
    pre = Preprocessor(max_plies=24).fit(df)
    crit, w = pre.ply_aux_targets(df)
    assert np.allclose(crit.sum(1), 1.0)
    R = df[[f"R_{i:02d}" for i in range(24)]].to_numpy()
    k = np.argmax(crit, 1)
    assert np.allclose(R[np.arange(len(df)), k], np.nanmin(R, 1))
    assert (w[crit > 0] >= 4.99).all() and (w[~np.isfinite(R)] == 0).all()


def test_physics_model_reproduces_clt_given_exact_compliance():
    """With the true compliance injected, the hybrid model's closed-form
    mechanics must match the CLT solver (stresses, R, SF, stiffness)."""
    # idealised ground truth (no hidden variability, no residual stress,
    # Tsai-Wu): the zero-initialised corrections then leave exact mechanics
    df = generate_dataset(n_configs=60, n_load_cases=3, seed=3, n_workers=1, verbose=False,
                          uncertainty=False, thermal=False, criterion="tsai_wu")
    pre = Preprocessor(max_plies=24).fit(df)
    model = PhysicsInformedSurrogate(**model_dims(pre)).double()
    model.set_stats(pre)
    for i in (0, 7, 33):
        row = df.iloc[[i]]
        h, E2 = row["thickness"].item(), row["E2"].item()
        A = np.array([[row["A11"].item(), row["A12"].item(), row["A16"].item()],
                      [row["A12"].item(), row["A22"].item(), row["A26"].item()],
                      [row["A16"].item(), row["A26"].item(), row["A66"].item()]])
        Lc = np.linalg.cholesky(h * E2 * np.linalg.inv(A))
        with torch.no_grad():
            model.head_compliance.weight.zero_()
            model.head_compliance.bias.copy_(torch.tensor(
                [np.log(Lc[0, 0]), np.log(Lc[1, 1]), np.log(Lc[2, 2]),
                 Lc[1, 0], Lc[2, 0], Lc[2, 1]]))
        ply, sc = pre.transform_inputs(row)
        with torch.no_grad():
            ph = model.physics(torch.from_numpy(ply).double(), torch.from_numpy(sc).double())
        n = int(row["n_plies"].item())
        for j, name in enumerate(("s1", "s2", "t12")):
            ref = row[[f"{name}_{k:02d}" for k in range(n)]].to_numpy()[0]
            assert np.allclose(ph["ply_stress"][0, :n, j].numpy(), ref, rtol=1e-6, atol=1e-6)
        ref_R = row[[f"R_{k:02d}" for k in range(n)]].to_numpy()[0]
        assert np.allclose(np.exp(ph["logR"][0, :n].numpy()), ref_R, rtol=1e-5)
        assert np.isclose(np.exp(ph["log_sf"].item()), row["safety_factor"].item(), rtol=1e-5)
        for key in ("Ex", "A11", "max_displacement", "max_abs_strain"):
            assert np.isclose(ph[key].item(), row[key].item(), rtol=1e-6), key


def test_non_dominated_sort_and_crowding():
    F = np.array([[1, 4], [2, 3], [3, 2], [4, 1], [3, 3], [5, 5]], float)
    fronts = non_dominated_sort(F, np.zeros(len(F)))
    assert set(fronts[0]) == {0, 1, 2, 3} and set(fronts[1]) == {4} and set(fronts[2]) == {5}
    # infeasible designs are dominated by every feasible one
    fronts = non_dominated_sort(F, np.array([0, 0, 0, 0, 0, 1.0]))
    assert 5 in fronts[-1]
    cd = crowding_distance(F[:4])
    assert np.isinf(cd[0]) and np.isinf(cd[3]) and np.all(np.isfinite(cd[1:3]))


def test_nsga2_with_clt_finds_feasible_designs():
    prob = DesignProblem(material=get_material("IM7/8552"), N=[400, 100, 50],
                         max_plies=12, max_thickness=2.0, max_displacement=5.0,
                         min_safety_factor=1.2)
    res = NSGA2(prob, clt_evaluator(), NSGA2Config(pop_size=20, generations=5,
                                                   verbose=False)).run()
    mask = res.pareto_mask()
    assert mask.any()
    for lam in (res.laminates[i] for i in np.where(mask)[0]):
        assert lam.n_plies <= 12 and set(np.abs(lam.angles)) <= {0, 45, 90}


def test_shear_coupling_measure_matches_abd():
    from laminate_surrogate.optimization import shear_coupling
    m = get_material("T300/5208")
    for half in ([0, 30, -30, 90], [45, -45, 0, 0], [0, 30, 0, 30], [30, 30, 30]):
        lam = symmetric(half, m)
        A = clt.abd_matrices(lam).A
        coupled = abs(A[0, 2]) + abs(A[1, 2]) > 1e-9 * A[0, 0]
        assert (shear_coupling(lam) > 1e-9) == coupled, half


def test_coupled_sampler_and_design_labelling():
    from laminate_surrogate.analysis import analyze_laminate
    from laminate_surrogate.dataset import label_designs
    from laminate_surrogate.laminate import DEFAULT_ANGLES, coupled_half_stack
    from laminate_surrogate.optimization import shear_coupling
    rng = np.random.default_rng(0)
    m = get_material("IM7/8552")
    halves = [coupled_half_stack(rng, int(rng.integers(2, 13))) for _ in range(200)]
    assert all(set(h) <= set(float(a) for a in DEFAULT_ANGLES) for h in halves)
    assert all(not any(str(a) == "-0.0" for a in h) for h in halves)
    frac_coupled = np.mean([shear_coupling(symmetric(h, m)) > 0.1 for h in halves])
    assert frac_coupled > 0.8
    from laminate_surrogate.dataset import default_settings
    N = [300.0, -50.0, 120.0]
    design = [{"half": halves[0], "material": m, "N": N, "cfg_id": 7}]
    # without hidden variability the label is the nominal analysis
    df = label_designs(design, n_workers=1, settings=default_settings(uncertainty=False))
    from laminate_surrogate.dataset import row_environment
    env = row_environment(m, 42, 7, 0, default_settings(uncertainty=False))
    ref = analyze_laminate(symmetric(halves[0], m), N, env=env)
    assert np.isclose(df["T_service"].iloc[0], env.T_service)
    assert np.isclose(df["safety_factor"].iloc[0], ref["safety_factor"])
    assert np.isclose(df["lpf_load"].iloc[0], ref["lpf_load"])
    assert np.isclose(df["structural_sf"].iloc[0], ref["structural_sf"])
    # with hidden variability the label belongs to a (reproducible) specimen
    a = label_designs(design, n_workers=1)
    b = label_designs(design, n_workers=1)
    assert np.isclose(a["safety_factor"].iloc[0], b["safety_factor"].iloc[0])
    assert not np.isclose(a["safety_factor"].iloc[0], ref["safety_factor"], rtol=1e-6)
    assert a["E1"].iloc[0] == m.E1  # inputs stay nominal


def test_uncertainty_penalty_is_conservative_and_calibrated():
    from laminate_surrogate.optimization import (calibrate_uncertainty_z,
                                                 objectives_and_violation, surrogate_evaluator)
    from laminate_surrogate.training import Surrogate
    df = _small()
    pre = Preprocessor(max_plies=24).fit(df)
    torch.manual_seed(0)
    members = [ARCHITECTURES["mlp"](**model_dims(pre)) for _ in range(3)]
    sur = Surrogate(members, pre, "mlp")
    s = sur.log_spread(df, ("structural_sf",))["structural_sf"]
    assert s.shape == (len(df),) and np.all(s >= 0) and np.any(s > 0)
    assert np.all(Surrogate(members[:1], pre, "mlp").log_spread(df, ("structural_sf",))
                  ["structural_sf"] == 0)
    cal = calibrate_uncertainty_z(sur, df, coverage=0.8)
    assert cal["z"] >= 0
    assert cal["overprediction_rate_with_penalty"] <= max(0.2 + 1e-9,
                                                          cal["overprediction_rate_no_penalty"])
    prob = DesignProblem(material=get_material("IM7/8552"), N=[400, 100, 50], max_plies=12)
    lams = [symmetric(h, prob.material) for h in ([0, 45, -45, 90], [0, 0, 90], [45, -45])]
    ev0 = surrogate_evaluator(sur)(prob, lams)
    prob.uncertainty_z = 2.0
    ev = surrogate_evaluator(sur)(prob, lams)
    assert np.all(ev["safety_factor_lcb"] <= ev["safety_factor"] + 1e-12)
    assert np.all(ev["displacement_ucb"] >= ev["displacement"] - 1e-12)
    _, cv0 = objectives_and_violation(prob, ev0, surrogate=True)
    _, cv = objectives_and_violation(prob, ev, surrogate=True)
    assert np.all(cv >= cv0 - 1e-12)


def test_optimiser_rejects_designs_cracked_in_cure():
    from laminate_surrogate.materials import Environment
    from laminate_surrogate.optimization import cure_cracked, objectives_and_violation
    kev = get_material("Kevlar49/epoxy")
    prob = DesignProblem(material=kev, N=[200.0, 0, 0], env=Environment(-55.0, 0.0))
    lams = [symmetric([0, 90, 0, 90], kev), symmetric([0, 0, 0], kev)]
    cc = cure_cracked(prob, lams)
    assert cc.tolist() == [True, False]
    ev = {"weight": np.ones(2), "stiffness": np.ones(2), "failure_load": np.ones(2),
          "failure_index": np.full(2, 0.1), "safety_factor": np.full(2, 5.0),
          "displacement": np.full(2, 0.1), "thickness": np.array([l.thickness for l in lams]),
          "coupling": np.zeros(2), "cure_cracked": cc}
    _, cv = objectives_and_violation(prob, ev, surrogate=False)
    assert cv[0] > 0 and cv[1] == 0


def test_finetune_history_is_appended_not_overwritten():
    base = {"train": [3.0, 2.0, 1.0], "val": [3.0, 2.0, 1.5], "lr": [1e-3] * 3,
            "train_time_s": 100.0, "best_val": 1.5}
    ft = {"train": [0.9, 0.8], "val": [1.4, 1.45], "lr": [5e-4] * 2,
          "train_time_s": 10.0, "best_val": 1.4}
    h = append_history(base, ft)
    assert h["train"] == [3.0, 2.0, 1.0, 0.9, 0.8] and len(h["val"]) == 5
    assert h["train_time_s"] == 110.0 and h["best_val"] == 1.4
    assert h["finetune_starts"] == [3]
    h2 = append_history(h, ft)  # a second fine-tuning phase
    assert h2["finetune_starts"] == [3, 5] and h2["train_time_s"] == 120.0
