# Deep-Learning Surrogate Modelling for Composite Laminate Failure Prediction and Optimisation

A research-oriented, fully local Python framework that

1. analyses composite laminates with **Classical Laminate Theory** (full ABD incl. `B ≠ 0`),
   **cure residual stresses**, five lamina **failure criteria** (max stress, max strain,
   Tsai-Hill, Tsai-Wu, **Hashin** as default), first-ply and ply-discount
   **progressive (last-ply) failure**, and **plate buckling** (Rayleigh–Ritz), giving a
   **structural safety factor** = min(material, buckling);
2. generates a **realistic synthetic dataset**: the model sees only **nominal design
   values**, while the ground truth belongs to a **manufactured specimen** with hidden
   tolerances (ply misalignment, ply-thickness and Vf variation, Weibull strength scatter);
3. grows the training set with **adaptive sampling** where an optimiser exposes surrogate
   weaknesses (coupled layups, optimiser-found designs);
4. trains and compares **deep-learning surrogates** (MLP, ResMLP, 1D CNN, physics-informed
   hybrid; 3-network ensembles) against **Linear Regression, Random Forest and Gradient
   Boosting** on accuracy *and* on **physical consistency**;
5. drives a **NSGA-II multi-objective optimiser** with the surrogate and **re-verifies every
   Pareto design with the solver**.

> **Ground truth vs. surrogate.** The solver (`clt.py`, `failure.py`, `buckling.py`,
> `analysis.py`) never imports ML code. Every table and figure labels values as
> *ground truth* or *surrogate*; surrogate predictions are only reported as verified after
> re-analysis with the solver.

## Results (thesis configuration, `configs/thesis.yaml`)

51,985 samples (39,986 random designs + 11,999 designs added by two rounds of adaptive
sampling), 4 load cases per design, **test set = 6,000 cases with stacking sequences never
seen in training**. Deep-learning rows are 3-network ensembles. All tables are in
[`results/`](results), figures in [`results/figures/`](results/figures), Turkish thesis
tables in [`docs/tez_tablolari.md`](docs/tez_tablolari.md).

> **Why R² is no longer 0.999.** An earlier version of this project trained on
> idealised data (no manufacturing scatter, the scattered material values given to the
> model as inputs, Tsai-Wu both in the data generator and in the physics-informed model)
> and reached R² ≈ 0.999. That was partly circular. Now the inputs are nominal and the
> labels come from a hidden specimen. Two specimens of the *same* nominal design differ
> by a median of 6 % (p95 29 %) in safety factor, an irreducible error no model can
> remove.

### Accuracy in physical units (R² / median relative error)

| target | Physics-informed | 1D CNN | ResMLP | MLP | Grad. Boosting | Random Forest | Linear Reg. |
|---|---|---|---|---|---|---|---|
| Structural safety factor | **0.964** / 9.1 % | **0.964 / 8.8 %** | 0.881 / 10.4 % | 0.949 / 11.2 % | 0.896 / 11.2 % | 0.613 / 31.5 % | 0.456 / 44.0 % |
| Material safety factor (FPF) | 0.945 / 10.4 % | **0.976 / 9.2 %** | 0.963 / 12.0 % | 0.952 / 11.8 % | 0.870 / 17.8 % | 0.584 / 30.8 % | 0.510 / 40.2 % |
| First-ply failure load | 0.934 / 10.4 % | **0.974 / 9.2 %** | 0.957 / 12.0 % | 0.947 / 11.8 % | 0.885 / 16.9 % | 0.659 / 29.1 % | 0.493 / 40.2 % |
| Last-ply failure load | 0.918 / 11.8 % | **0.963 / 9.4 %** | 0.945 / 12.3 % | 0.933 / 13.2 % | 0.854 / 18.5 % | 0.630 / 29.0 % | 0.504 / 38.5 % |
| Inverse buckling load 1/N_cr (all cases) | 0.982 / **8.4 %** | **0.988** / 9.4 % | 0.952 / 10.7 % | 0.934 / 12.8 % | 0.981 / 10.0 % | 0.610 / 30.0 % | 0.290 / 50.2 % |
| Buckling load N_cr, buckling-governed cases | **0.962 / 7.7 %** | 0.607 / 8.0 % | ≪ 0 / 8.8 % | 0.873 / 10.8 % | ≪ 0 / 8.3 % | 0.873 / 32.1 % | ≪ 0 / 54.6 % |
| Max failure index (Hashin) | 0.920 / 14.1 % | **0.936 / 13.8 %** | 0.843 / 18.0 % | 0.802 / 17.9 % | 0.759 / 22.6 % | 0.468 / 32.6 % | 0.211 / 54.8 % |
| Max displacement | **0.993 / 3.5 %** | 0.989 / 4.9 % | 0.980 / 6.9 % | 0.974 / 7.6 % | 0.897 / 15.7 % | 0.701 / 28.7 % | 0.627 / 36.9 % |
| A11 | 0.995 / 3.0 % | **0.997 / 2.6 %** | 0.994 / 3.2 % | 0.989 / 4.4 % | 0.987 / 4.7 % | 0.883 / 14.1 % | 0.946 / 11.1 % |
| D11 | 0.988 / **5.8 %** | **0.992** / 6.1 % | **0.992** / 6.0 % | 0.974 / 10.3 % | **0.992** / 6.2 % | 0.849 / 23.1 % | 0.963 / 14.7 % |

**How buckling is scored.** A laminate under pure tension does not buckle. Earlier versions
stored a sentinel N_cr = 10⁶ N/mm for such cases and computed R² on it, which inflated the
score (a model only had to separate "buckles / does not buckle"). The surrogates now predict
the **inverse buckling load 1/N_cr ≥ 0** (exactly 0 = no buckling) and N_cr is reported
**only on cases that actually buckle**. Over all buckling cases N_cr spans more than four
orders of magnitude, so its physical-scale R² is dominated by a few very stiff panels whose
buckling load is irrelevant for design, and it is negative for every model (log-scale R²:
physics-informed 0.954, CNN 0.889, median error 8.7 % / 9.3 %). The design-relevant number is
the R² on the cases where buckling governs the structural safety factor (row above).

![Model comparison, physical R²](results/figures/model_comparison_r2.png)

| Predicted vs. ground truth: structural safety factor | Error distribution: structural safety factor |
|---|---|
| ![](results/figures/pred_vs_true_structural_sf.png) | ![](results/figures/error_dist_structural_sf.png) |

### Ply level and critical ply

| model | σ1 R² | σ2 R² | τ12 R² | critical **orientation** correct | critical ply within 2 % / 5 % of min R |
|---|---|---|---|---|---|
| **Physics-informed** | **0.994** | **0.989** | **0.994** | **82.4 %** | 67.0 % / **84.7 %** |
| 1D CNN | 0.881 | 0.975 | 0.972 | 82.0 % | **67.1 %** / **84.7 %** |
| ResMLP | 0.350 | 0.852 | 0.710 | 63.1 % | 50.4 % / 66.8 % |
| MLP | 0.279 | 0.758 | 0.422 | 54.7 % | 42.8 % / 58.3 % |

With hidden ply misalignment and thickness scatter, plies of the same nominal orientation
are no longer exact ties: which one fails first is decided by noise the model cannot
see. The fair target is the critical *orientation*, not the exact ply index.

### Physical consistency (`results/physics_consistency_metrics.csv`, test set)

| model | LPF < FPF | Voigt violation (Ex > A11/h …) | SF·\|N\| vs FPF | failure index vs SF contradiction | load-scaling drift (N → 2N) | equilibrium error | z-symmetry error | residual-stress net force |
|---|---|---|---|---|---|---|---|---|
| ground truth (specimen) | 0 % | 0 % | – | 0 % | – | 1.4 %* | 3.4 MPa* | – |
| **Physics-informed** | **0 %** | **0 %** | **0 %** | **0 %** | **0 %** | **4.9 %** | **0 MPa** | **0 MPa** |
| 1D CNN | 0 % | 23.9 % | 0 % | 0 % | 0 % | 11.5 % | 4.4 MPa | – |
| ResMLP | 0 % | 34.9 % | 0 % | 0 % | 0 % | 31.9 % | 21.3 MPa | – |
| MLP | 0 % | 22.3 % | 0 % | 0 % | 0 % | 54.8 % | 22.3 MPa | – |
| Gradient Boosting | 15.5 % | 32.0 % | 10.2 % | 3.4 % | 4.2 % | – | – | – |
| Random Forest | 0 % | 4.1 % | 9.1 % | 1.4 % | 4.5 % | – | – | – |
| Linear Regression | 7.5 % | 11.1 % | 0 % | 7.4 % | 7.2 % | – | – | – |

\* The real specimens are slightly unsymmetric and their thicknesses differ from nominal,
so the ground truth itself does not satisfy nominal equilibrium or symmetry exactly.

Every deep-learning surrogate enforces, **by construction**: load-independent stiffness,
scale-invariant failure loads, `SF = FPF/|N|`, `LPF ≥ FPF`, linear strain through the
thickness and a failure index that agrees with the safety factor
(`fi_max = SF^(−k)`, `k > 0`, so `fi_max ≥ 1 ⇔ SF ≤ 1`). The physics-informed hybrid
additionally obeys the Voigt bound and mid-plane symmetry (stiffness and stresses come from
one shared compliance matrix), and its learned residual-stress correction is projected onto
the self-equilibrated subspace (zero net force and moment). These are architectural
guarantees for the listed checks, not a claim that the predictions are exact: the total
predicted ply stresses still deviate from the applied load by 4.9 % (equilibrium error),
because the specimen labels themselves contain scatter.

### Robustness: held-out stress test (4,333 coupled / optimiser-found layups)

| model | SF median error | SF p95 error | critical orientation |
|---|---|---|---|
| 1D CNN | **10.4 %** | **41.7 %** | **89.1 %** |
| Physics-informed | 11.4 % | 44.1 % | 88.2 % |
| ResMLP | 13.5 % | 45.3 % | 78.0 % |
| MLP | 14.8 % | 52.7 % | 73.4 % |
| Gradient Boosting | 23.2 % | 77.7 % | – |

### Example laminates (physics-informed surrogate vs. nominal solver)

| case | structural SF (solver) | SF error | governing | critical ply orientation |
|---|---|---|---|---|
| Quasi-isotropic skin, uniaxial tension | 0.57 | −6.2 % | material | ✔ |
| Cross-ply, biaxial load | 0.44 | −8.8 % | material | ✔ |
| Torsion tube wall (±45), shear | 0.13 | +9.6 % | buckling | ✔ |
| FS monocoque side panel, combined | 0.61 | −13.5 % | buckling | ✔ |
| E-glass fairing, compression + shear | 0.04 | +6.8 % | buckling | ✘ |
| Kevlar impact layer, tension | 0.33 | −1.7 % | material | ✔ |

### Computational cost (CPU, 12-thread laptop)

| method | µs per design | vs. full solver |
|---|---|---|
| Solver: FPF (5 criteria) + residual stress + buckling | 14,137 | 2.2× |
| Solver: + progressive LPF | 30,739 | 1× |
| MLP surrogate, batch of 10,000 | 80 | **383×** |
| Physics-informed surrogate, batch of 10,000 | 253 | 121× |
| 1D CNN surrogate, batch of 10,000 | 654 | 47× |
| Surrogate, single design | 8,600–21,900 | 1.4–3.6× |

The surrogate pays off for **batched** evaluation. One-at-a-time inference is
dominated by preprocessing and ensemble overhead.

### Multi-objective optimisation (physics-informed surrogate)

IM7/8552, design load N = (600, 200, 100) N/mm, angles {0, ±45, 90}, ≤ 24 plies,
thickness ≤ 3.2 mm, displacement ≤ 3 mm, **structural** safety factor ≥ 1.5 (5 %
surrogate margin):

* 24,160 surrogate evaluations in **16.1 s**, vs. **91.1 s** for the same NSGA-II run driven
  by the solver (5.6×).
* **122 of 160** surrogate Pareto designs (76 %) satisfy all constraints when re-analysed
  with the solver. Mean error on the Pareto set: stiffness 2.1 %, failure load 45.6 %.
* The lightest solver-verified design from the surrogate run is 3.70 kg/m²; the
  solver-driven run finds 3.29 kg/m².
* **The optimiser exploits surrogate errors.** On the Pareto front the physics-informed
  surrogate over-predicts the safety factor by 46 % on average (test-set median error is
  10 %): the search drifts towards designs where the model is optimistic. The same run with
  the 1D CNN surrogate gives an 18 % failure-load error on its Pareto set (94 / 140 designs
  feasible, lightest verified design also 3.70 kg/m²). Surrogate-driven designs must
  therefore always be re-verified, and refined, with the solver.

| Weight vs. stiffness | Surrogate-driven vs. solver-driven Pareto sets |
|---|---|
| ![](results/figures/pareto_weight_vs_stiffness.png) | ![](results/figures/pareto_surrogate_vs_clt_driven.png) |

### Main findings

1. With realistic data the best surrogates reach R² ≈ 0.96–0.98 on safety factors and
   failure loads (median error ~9 %, of which ~6 % is irreducible specimen scatter).
2. The **1D CNN** is the most accurate on failure loads and on the stress test. The
   **physics-informed hybrid** is the most accurate on ply stresses, displacement,
   critical-ply orientation and buckling-governed cases (N_cr R² 0.96), and is the only
   model that passes every consistency check above.
3. Architectural constraints (load-free stiffness trunk, direction-only failure loads,
   `LPF = FPF·e^softplus`, `fi_max = SF^(−k)`, self-equilibrated residual stress) remove
   those violation classes completely. Classical ML models violate them in 1–16 % of cases.
4. **Adaptive sampling** (run with the current physics: Hashin, buckling, residual stress,
   specimen scatter): a physics-informed ensemble trained on the 39,986 random designs was
   attacked with 30 NSGA-II design problems plus coupled layups; the worst-predicted designs
   were labelled with the solver and added in two rounds of 6,000. On the held-out stress
   test the structural-SF median error fell from 11.5 % to 9.7 %, the p95 error from 58.5 %
   to 45.1 %, and the share of cases with > 10 % error from 61.5 % to 55.6 %, while the
   original test set did not degrade (10.3 % → 9.6 %)
   ([`results/adaptive/adaptive_log.csv`](results/adaptive/adaptive_log.csv)).

## Project structure

```
laminate_surrogate/
  materials.py      material database (+ thermal data), micromechanics, hidden specimen tolerances
  laminate.py       laminate definition, random / balanced / coupled stacking generators
  clt.py            CLT: Q, Q̄, A/B/D, thermal resultants, ply stresses, effective properties
  failure.py        max stress, max strain, Tsai-Hill, Tsai-Wu, Hashin; residual-aware strength ratio
  buckling.py       Rayleigh–Ritz buckling of a simply supported plate (D16/D26, D*)
  analysis.py       FPF, progressive LPF, buckling, structural SF, load sweeps (ground truth)
  dataset.py        nominal designs, specimen labelling, relabelling, validity checks
  adaptive.py       adaptive sampling (design problems, optimiser candidates, selection)
  preprocessing.py  features, target transforms, stacking-sequence group split
  models.py         MLP, ResMLP, 1D CNN, physics-informed hybrid (consistent by construction)
  training.py       weighted ply loss, critical-ply head, ensembles, parallel training, Surrogate
  evaluation.py     baselines, metrics, critical-ply metrics, physical-consistency metrics
  optimization.py   NSGA-II, constraints (structural SF, balance, validity), solver verification
  visualization.py  engineering plots
scripts/            generate_dataset, adaptive_sampling, rebuild_thesis_data, train_and_evaluate,
                    validate_examples, optimize_laminate, run_pipeline
examples/           01_clt_analysis.py  02_surrogate_prediction.py  03_optimize_custom.py
configs/            thesis.yaml (results above), default.yaml, quick.yaml (smoke test)
data/               laminate_dataset_v4.csv.gz, splits_v4.json, stress_test_v3.csv.gz, example/
                    (laminate_dataset_v3 = random designs relabelled, input of adaptive sampling)
models/             trained ensembles (*.pt) + training histories
results/            metrics tables, figures/, optimization/, adaptive/
docs/methodology.md equations, sampling, tolerances, models, metrics, limitations
tests/              55 unit tests (closed-form CLT / buckling / Hashin checks, consistency)
```

## Installation

Python ≥ 3.10, CPU only, no external services.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

(On Linux/macOS use `.venv/bin/python`.)

## Usage

```powershell
.venv\Scripts\python -m pytest -q
```

```powershell
.venv\Scripts\python scripts\run_pipeline.py --config configs\quick.yaml
```

Reproduce the thesis results in three steps (12-thread laptop): relabel the stored designs
with the current physics (v3), run two rounds of adaptive sampling (v4, ~1 h), then train,
evaluate and optimise (~2.3 h):

```powershell
.venv\Scripts\python scripts\rebuild_thesis_data.py
```

```powershell
.venv\Scripts\python scripts\adaptive_sampling.py
```

```powershell
.venv\Scripts\python scripts\run_pipeline.py --config configs\thesis.yaml --skip-dataset
```

`configs/default.yaml` generates a fresh dataset from scratch into its own folders
(`data/laminate_dataset_default.csv.gz`, `models_default/`, `results_default/`), so it never
overwrites the thesis results.

```powershell
.venv\Scripts\python scripts\train_and_evaluate.py --config configs\thesis.yaml --eval-only
```

Any config value can be overridden, e.g. switch off the hidden scatter
(`--set dataset.uncertainty=false`), change the criterion (`dataset.criterion=tsai_wu`) or
the buckling panel (`"dataset.buckling_panel=[300,300]"`).

Library use:

```python
from laminate_surrogate import analyze_laminate, get_material, symmetric
from laminate_surrogate.training import Surrogate, design_frame

lam = symmetric([0, 45, -45, 90], get_material("IM7/8552"))
truth = analyze_laminate(lam, N=[600, 150, 80])           # solver, nominal design
sur = Surrogate.load("models/cnn.pt")
pred = sur.predict(design_frame([lam], [600, 150, 80]))    # surrogate estimate
print(truth["structural_sf"], pred["structural_sf"][0])
```

## Units

MPa, mm, N/mm (`N`, `A`), N·mm (`D`), K, kg/m³, kg/m². Ply 0 is the bottom ply. "Max
displacement" is the largest relative in-plane displacement between opposite corners of a
500 × 500 mm reference panel (both diagonals, independent of the shear sign). Buckling
uses a simply supported 200 × 200 mm panel.

## Scope and limitations

Thin-plate CLT (no interlaminar / free-edge stresses), linear buckling of a simply
supported panel (no post-buckling), linear-elastic residual stresses with an effective ΔT,
ply-discount progressive failure as an engineering estimate, representative textbook
material data and typical (not process-specific) tolerances. The surrogate predicts the
expected behaviour of a manufactured specimen from nominal inputs and is valid only inside
the sampled design space. Optimised designs must be verified with the solver. See
[docs/methodology.md](docs/methodology.md).

## Author

**alicankrdnz** · GitHub: [github.com/alicankrdnz](https://github.com/alicankrdnz)

Questions and feedback are welcome via GitHub issues.

## License

All rights reserved. The code, data and models are published for viewing only; any use,
copying, modification or redistribution requires written permission. See [LICENSE](LICENSE).
