# Deep-Learning Surrogate Modelling for Composite Laminate Failure Prediction and Optimisation

A research-oriented, fully local Python framework that

1. analyses composite laminates with **Classical Laminate Theory** (full ABD incl. `B ≠ 0`),
   **hygrothermal residual stresses** (cure → service temperature and absorbed moisture,
   Chamis matrix degradation, residual matrix cracking), five lamina **failure criteria**
   (max stress, max strain, Tsai-Hill, Tsai-Wu, **Hashin** as default), first-ply and
   ply-discount **progressive (last-ply) failure**, **plate buckling** (Rayleigh–Ritz),
   **post-buckling capacity** and **free-edge delamination onset**, giving a
   **structural safety factor** = min(material, buckling, delamination) and a
   **collapse safety factor** = min(post-buckling capacity, delamination);
2. generates a **realistic synthetic dataset**: the model sees only **nominal design
   values** and the service environment, while the ground truth belongs to a
   **manufactured specimen** with hidden tolerances (ply misalignment, ply-thickness and Vf
   variation, Weibull strength scatter);
3. grows the training set with **adaptive sampling** where an optimiser exposes surrogate
   weaknesses (coupled layups, optimiser-found designs);
4. trains and compares **deep-learning surrogates** (MLP, ResMLP, 1D CNN, physics-informed
   hybrid; 3-network ensembles) against **Linear Regression, Random Forest and Gradient
   Boosting** on accuracy *and* on **physical consistency**;
5. drives a **NSGA-II multi-objective optimiser** with the surrogate and **re-verifies every
   Pareto design with the solver**;
6. **validates the solver (and the surrogate) against published experiments**: free-edge
   delamination of three quasi-isotropic laminates, rail-shear failure, and buckling and
   post-buckling collapse of a compression panel.

> **Ground truth vs. surrogate.** The solver (`clt.py`, `failure.py`, `buckling.py`,
> `analysis.py`) never imports ML code. Every table and figure labels values as
> *ground truth* or *surrogate*; surrogate predictions are only reported as verified after
> re-analysis with the solver.

## Results (thesis configuration, `configs/thesis.yaml`)

51,979 samples (39,979 random designs + 12,000 designs added by two rounds of adaptive
sampling), 4 load cases per design, service temperature −55…70 °C and moisture 0…M_max per
sample, **test set = 5,999 cases with stacking sequences never seen in training**.
Governing mode in the data: buckling 61 %, material 36 %, delamination 3 %.
Deep-learning rows are 3-network ensembles. All tables are in [`results/`](results),
figures in [`results/figures/`](results/figures), Turkish thesis tables in
[`docs/tez_tablolari.md`](docs/tez_tablolari.md).

> **Why R² is not 0.999.** An earlier version of this project trained on idealised data
> (no manufacturing scatter, the scattered material values given to the model as inputs)
> and reached R² ≈ 0.999. That was partly circular. Now the inputs are nominal and the
> labels come from a hidden specimen. Two specimens of the *same* nominal design differ
> by a median of about 6 % in safety factor, an irreducible error no model can remove.

### Validation against published experiments (`scripts/validate_experiments.py`)

There is no own test data, so the solver is compared with published NASA test results
([`data/experimental/benchmarks.json`](data/experimental/benchmarks.json), every number
with its source):

| experiment | quantity | test | solver | error | surrogate (1D CNN) | error |
|---|---|---|---|---|---|---|
| O'Brien A [45/−45/0/90]s, T300/5208 | delamination onset strain | 0.57 % | 0.58 % | +2 % *(calibration)* | 0.80 % | +40 % |
| O'Brien C [45/0/−45/90]s | delamination onset strain | 0.65 % | 0.62 % | −5 % | 0.97 % | +49 % |
| O'Brien B [0/45/−45/90]s | delamination onset strain | 0.73 % | 0.66 % | −10 % | 0.89 % | +21 % |
| Rail shear T300/976 [0₆/90₆]s | final failure Nxy | 117.1 N/mm | 95.0 N/mm | −19 % | 127.7 N/mm | +9 % |
| Starnes & Rouse panel C4 (compression) | buckling load | 259 N/mm | 240 N/mm | −7 % | – | – |
| Starnes & Rouse panel C4 (compression) | post-buckling collapse | 568 N/mm | 654 N/mm | +15 % | – | – |

* The solver also predicts the **delaminating interface** observed in all three O'Brien
  laminates (0/90 for A, −45/90 for B and C) and their ranking. The boundary-layer length
  of the free-edge model (0.5 × sublaminate thickness) was fitted to laminate A only;
  B and C are independent.
* Rail shear is conservative because the ply-discount model has no shear nonlinearity or
  in-situ strength. The C4 collapse is 15 % unconservative (effective-width estimate, no
  transverse-shear failure at the buckle nodal line). Published nonlinear FE analyses of
  the same tests are within 0–10 %.
* The C4 panel (508 × 171 mm) lies outside the surrogate's training space, so only the
  solver is compared. The surrogate's delamination predictions are its weakest output
  (see below) and over-predict the onset strain by 21–49 %.

![Validation against experiments](results/figures/experimental_validation.png)

### Accuracy in physical units (R² / median relative error)

| target | Physics-informed | 1D CNN | ResMLP | MLP | Grad. Boosting | Random Forest | Linear Reg. |
|---|---|---|---|---|---|---|---|
| Structural safety factor | 0.956 / 9.0 % | **0.961 / 8.4 %** | 0.949 / 11.0 % | 0.927 / 13.0 % | 0.869 / 12.2 % | 0.402 / 46.8 % | 0.373 / 49.6 % |
| Collapse safety factor (post-buckling) | 0.960 / 7.4 % | **0.966 / 7.0 %** | 0.955 / 9.7 % | 0.938 / 10.7 % | 0.871 / 13.3 % | 0.556 / 26.0 % | 0.557 / 32.6 % |
| Material safety factor (FPF) | 0.948 / 8.9 % | **0.967 / 8.1 %** | 0.954 / 10.4 % | 0.949 / 11.0 % | 0.843 / 18.4 % | 0.568 / 31.2 % | 0.584 / 37.6 % |
| First-ply failure load | 0.924 / 8.9 % | **0.953 / 8.1 %** | 0.929 / 10.4 % | 0.920 / 11.0 % | 0.843 / 17.5 % | 0.584 / 30.0 % | 0.498 / 37.6 % |
| Last-ply failure load | 0.911 / 11.9 % | **0.961 / 9.0 %** | 0.937 / 11.4 % | 0.931 / 11.9 % | 0.843 / 18.0 % | 0.601 / 29.0 % | 0.500 / 37.2 % |
| Inverse buckling load 1/N_cr (all cases) | 0.961 / 10.2 % | **0.976 / 9.8 %** | 0.959 / 13.9 % | 0.962 / 15.2 % | 0.967 / 10.6 % | 0.566 / 38.9 % | 0.248 / 50.2 % |
| Buckling load N_cr, buckling-governed cases | **0.933 / 8.7 %** | ≪ 0 / 8.4 % | ≪ 0 / 11.2 % | 0.805 / 13.3 % | ≪ 0 / 9.3 % | 0.684 / 46.8 % | ≪ 0 / 53.6 % |
| Inverse delamination load 1/N_d (all cases) | 0.508 / 26.8 % | **0.529 / 22.6 %** | 0.400 / 30.5 % | 0.410 / 28.2 % | 0.008 / 34.0 % | < 0 / 36.9 % | 0.260 / 51.2 % |
| Delamination load N_d, delamination-governed | 0.445 / 30.9 % | **0.788 / 19.1 %** | ≪ 0 / 37.8 % | 0.126 / 41.8 % | 0.651 / 35.1 % | 0.565 / 42.7 % | ≪ 0 / 41.1 % |
| Max failure index (Hashin) | **0.907** / 19.3 % | 0.906 / **17.8 %** | 0.816 / 24.5 % | 0.801 / 25.5 % | 0.604 / 34.9 % | 0.351 / 57.4 % | 0.222 / 74.3 % |
| Max displacement | **0.819 / 3.4 %** | 0.810 / 5.3 % | 0.787 / 10.0 % | 0.777 / 8.2 % | 0.721 / 16.0 % | 0.549 / 29.7 % | 0.502 / 36.8 % |
| A11 | **0.995** / 3.0 % | **0.995 / 2.9 %** | 0.994 / 3.5 % | 0.991 / 3.9 % | 0.987 / 5.1 % | 0.879 / 14.7 % | 0.944 / 11.2 % |
| D11 | 0.984 / 6.3 % | 0.989 / 6.8 % | 0.986 / 6.5 % | 0.971 / 9.7 % | **0.991 / 6.2 %** | 0.841 / 22.8 % | 0.961 / 15.2 % |

**How buckling and delamination are scored.** A laminate under pure tension does not
buckle, and a unidirectional laminate does not delaminate. The surrogates therefore predict
the **inverse loads 1/N_cr ≥ 0 and 1/N_d ≥ 0** (exactly 0 = never), and N_cr / N_d are
reported on the cases where that mode governs the structural safety factor. Over all cases
both span several orders of magnitude, so their physical-scale R² is dominated by a few
irrelevant, very large values (log-scale R² on buckling cases: physics-informed 0.96,
CNN 0.91). **Delamination is the weakest output** (median error 19–27 %): it depends on
interface-level stress gradients that a ply-sequence model resolves only coarsely, and it
governs only 3 % of the training samples.

![Model comparison, physical R²](results/figures/model_comparison_r2.png)

| Predicted vs. ground truth: structural safety factor | Error distribution: structural safety factor |
|---|---|
| ![](results/figures/pred_vs_true_structural_sf.png) | ![](results/figures/error_dist_structural_sf.png) |

### Ply level and critical ply

| model | σ1 R² | σ2 R² | τ12 R² | critical **orientation** correct | critical ply within 2 % / 5 % of min R |
|---|---|---|---|---|---|
| **Physics-informed** | **0.990** | **0.981** | **0.982** | **76.3 %** | **64.7 % / 82.6 %** |
| 1D CNN | 0.905 | 0.972 | 0.967 | 75.7 % | 64.3 % / 82.3 % |
| ResMLP | < 0 | 0.864 | 0.737 | 51.4 % | 42.9 % / 57.5 % |
| MLP | 0.207 | 0.766 | 0.421 | 44.9 % | 36.2 % / 49.6 % |

With hidden ply misalignment and thickness scatter, plies of the same nominal orientation
are no longer exact ties: which one fails first is decided by noise the model cannot
see. The fair target is the critical *orientation*, not the exact ply index.

### Physical consistency (`results/physics_consistency_metrics.csv`, test set)

| model | LPF < FPF | Voigt violation (Ex > A11/h …) | SF·\|N\| vs FPF | failure index vs SF contradiction | load-scaling drift (N → 2N) | equilibrium error | z-symmetry error | residual-stress net force |
|---|---|---|---|---|---|---|---|---|
| ground truth (specimen) | 0 % | 0 % | – | 0 % | – | 1.4 %* | 3.4 MPa* | – |
| **Physics-informed** | **0 %** | **0 %** | **0 %** | **0 %** | **0 %** | **4.7 %** | **0 MPa** | **0 MPa** |
| 1D CNN | 0 % | 20.6 % | 0 % | 0 % | 0 % | 12.8 % | 5.0 MPa | – |
| ResMLP | 0 % | 29.6 % | 0 % | 0 % | 0 % | 35.7 % | 19.4 MPa | – |
| MLP | 0 % | 30.9 % | 0 % | 0 % | 0 % | 59.8 % | 19.2 MPa | – |
| Gradient Boosting | 23.8 % | 34.1 % | 10.8 % | 3.9 % | 3.5 % | – | – | – |
| Random Forest | 0 % | 3.9 % | 9.5 % | 1.0 % | 4.7 % | – | – | – |
| Linear Regression | 14.2 % | 11.7 % | 0 % | 2.6 % | 3.3 % | – | – | – |

\* The real specimens are slightly unsymmetric and their thicknesses differ from nominal,
so the ground truth itself does not satisfy nominal equilibrium or symmetry exactly.

Every deep-learning surrogate enforces, **by construction**: load-independent stiffness,
scale-invariant failure loads, `SF = FPF/|N|`, `LPF ≥ FPF`, linear strain through the
thickness, a failure index that agrees with the safety factor (`fi_max = SF^(−k)`,
`k > 0`), and the same formulas as the solver for the derived quantities
(structural SF = min(material, buckling, delamination), post-buckling capacity
`√(λ_cr·λ_mat)` when buckling comes first, collapse SF). The physics-informed hybrid
additionally obeys the Voigt bound and mid-plane symmetry, and its learned residual-stress
correction is scaled by the free hygrothermal strain mismatch and projected onto the
self-equilibrated subspace (zero net force and moment).

### Robustness: held-out stress test (4,330 coupled / optimiser-found layups)

| model | SF median error | SF p95 error | structural SF median error | critical orientation |
|---|---|---|---|---|
| Physics-informed | **10.8 %** | **39.4 %** | **9.9 %** | 83.1 % |
| 1D CNN | 11.3 % | 44.3 % | 10.2 % | **83.5 %** |
| ResMLP | 13.1 % | 46.6 % | 12.4 % | 69.4 % |
| MLP | 15.6 % | 57.7 % | 14.3 % | 63.2 % |
| Gradient Boosting | 28.2 % | 106.1 % | 16.5 % | – |

### Example laminates (1D CNN surrogate vs. nominal solver, room temperature, dry)

| case | structural SF (solver) | SF error | governing | critical ply orientation |
|---|---|---|---|---|
| Quasi-isotropic skin, uniaxial tension | 0.38 | +14.7 % | material | ✔ |
| Cross-ply, biaxial load | 0.21 | +33.1 % | material | ✔ |
| Torsion tube wall (±45), shear | 0.13 | +8.8 % | buckling | ✔ |
| FS monocoque side panel, combined | 0.61 | −5.7 % | buckling | ✔ |
| E-glass fairing, compression + shear | 0.04 | +10.6 % | buckling | ✔ |
| Kevlar impact layer, tension | 1.97 | **−86 %** | delamination | ✘ |

The Kevlar case shows a real weakness: Kevlar/epoxy cross-plies often **crack under
residual stress alone** (large transverse expansion mismatch). At room temperature and
dry this laminate just stays intact, but the surrogate places it on the cracked side of
that switch. Such regime boundaries are exactly where single designs can be badly wrong,
even when the average error is small.

### Computational cost (CPU, 12-thread laptop)

| method | µs per design | vs. full solver |
|---|---|---|
| Solver: FPF (5 criteria) + residual stress + buckling + delamination | 9,329 | 1.9× |
| Solver: + progressive LPF | 17,926 | 1× |
| MLP surrogate, batch of 10,000 | 45 | **401×** |
| Physics-informed surrogate, batch of 10,000 | 159 | 113× |
| 1D CNN surrogate, batch of 10,000 | 398 | 45× |
| Surrogate, single design | 5,700–15,200 | 1.2–3.2× |

The surrogate pays off for **batched** evaluation. One-at-a-time inference is
dominated by preprocessing and ensemble overhead.

### Multi-objective optimisation (1D CNN surrogate)

IM7/8552, design load N = (600, 200, 100) N/mm, angles {0, ±45, 90}, ≤ 24 plies,
thickness ≤ 3.2 mm, displacement ≤ 3 mm, **structural** safety factor ≥ 1.5 (now including
delamination, 5 % surrogate margin):

* 24,160 surrogate evaluations in **16.8 s**, vs. **116.7 s** for the same NSGA-II run
  driven by the solver (7.0×).
* Only **3 of 31** surrogate Pareto designs satisfy all constraints when re-analysed with
  the solver. Mean error on the Pareto set: stiffness 2.3 %, failure load 23.6 %
  (45.6 % in the previous version without delamination).
* The lightest solver-verified design from the surrogate run is 4.94 kg/m²; the
  solver-driven run finds 4.52 kg/m².
* Verifying the **whole final population** (160 designs, ~1 s of solver time) instead of
  only the surrogate's Pareto front yields **17** solver-feasible designs instead of 3.
* **The optimiser exploits surrogate errors.** In this load case the CLT-optimal designs
  (0°/45°-rich, unbalanced) are predicted ~24 % too weak, and the surrogate's own picks ~24 %
  too strong. The search drifts towards designs where the model is optimistic, so
  surrogate-driven designs must always be re-verified, and refined, with the solver.

**Uncertainty penalty (tested, off by default).** `optimization.uncertainty_z` replaces the
surrogate constraints by the conservative bounds SF·e^(−z·s) and d·e^(+z·s), where s is the
spread of log(prediction) over the 3 ensemble members (optionally with a floor s₀).
`uncertainty_z: auto` calibrates z on the held-out stress test, cutting the share of
over-predicted safety factors there from 39 % to 10 % (z = 1.47). In the optimisation it
did **not** help ([`uncertainty_penalty_study.csv`](results/optimization/uncertainty_penalty_study.csv)):

| setting | surrogate Pareto designs | solver-feasible (Pareto) | solver-feasible (final population) |
|---|---|---|---|
| no penalty (default) | 31 | **3** | **17** |
| spread penalty, z = 1.47 | 10 | 1 | – |
| spread with floor s₀ = 0.128, z = 0.90 | 0 | 0 | 7 |
| same, without the fixed 5 % margin | 8 | 0 | 5 |

The ensemble spread correlates only weakly with the error (Spearman 0.18). The optimiser
moves into regions where all members agree but are wrong together (spread 0.5–6 % on the
Pareto set vs. 13 % median on the stress test). With a floor it cannot escape that way, but
the bias in the selected region (~20 %) exceeds any margin calibrated on general data
(selection effect), so the penalty only removes designs. Better options are a targeted
adaptive-sampling round on the optimisation problem itself, or a solver-in-the-loop final
selection like the population check above.

| Weight vs. stiffness | Surrogate-driven vs. solver-driven Pareto sets |
|---|---|
| ![](results/figures/pareto_weight_vs_stiffness.png) | ![](results/figures/pareto_surrogate_vs_clt_driven.png) |

### Main findings

1. The solver reproduces the published experiments within −19 % … +15 %, including the
   delaminating interface of every O'Brien laminate (one calibration point, five
   independent validation points).
2. With realistic data the best surrogates reach R² ≈ 0.95–0.97 on material, structural
   and collapse safety factors (median error 7–9 %, of which ~6 % is irreducible specimen
   scatter). Free-edge delamination is much harder (R² ≈ 0.5, median error 20–27 %).
3. The **1D CNN** is the most accurate on safety factors, failure loads and delamination.
   The **physics-informed hybrid** is the most accurate on ply stresses, critical-ply
   orientation, buckling-governed cases (N_cr R² 0.93) and the stress test, and is the only
   model that passes every consistency check above.
4. Architectural constraints remove whole classes of physical violations; classical ML
   models violate them in 1–24 % of cases.
5. **Adaptive sampling**: a physics-informed ensemble trained on the random designs was
   attacked with 30 NSGA-II design problems plus coupled layups; the worst-predicted
   designs were labelled with the solver and added in two rounds of 6,000. On the held-out
   stress test the structural-SF median error fell from 13.1 % to 10.4 % and the SF p95
   error from 57.2 % to 41.0 %, while the original test set did not degrade
   ([`results/adaptive/adaptive_log.csv`](results/adaptive/adaptive_log.csv)).

## Project structure

```
laminate_surrogate/
  materials.py      material database, hygrothermal data, Chamis degradation, environments,
                    micromechanics, hidden specimen tolerances
  laminate.py       laminate definition, random / balanced / coupled stacking generators
  clt.py            CLT: Q, Q̄, A/B/D, hygrothermal resultants, ply stresses, effective properties
  failure.py        max stress, max strain, Tsai-Hill, Tsai-Wu, Hashin; residual-aware strength ratio
  buckling.py       Rayleigh–Ritz buckling of a simply supported plate (D16/D26, D*)
  analysis.py       residual cracking, FPF, progressive LPF, buckling, post-buckling,
                    free-edge delamination, structural / collapse SF (ground truth)
  dataset.py        nominal designs, environments, specimen labelling, validity checks
  adaptive.py       adaptive sampling (design problems, optimiser candidates, selection)
  preprocessing.py  features, target transforms, derived quantities, group split
  models.py         MLP, ResMLP, 1D CNN, physics-informed hybrid (consistent by construction)
  training.py       weighted ply loss, critical-ply head, ensembles, parallel training, Surrogate
  evaluation.py     baselines, metrics, critical-ply metrics, physical-consistency metrics
  optimization.py   NSGA-II, constraints (structural SF, balance, validity), solver verification
  visualization.py  engineering plots
scripts/            generate_dataset, rebuild_thesis_data, adaptive_sampling, train_and_evaluate,
                    validate_examples, validate_experiments, optimize_laminate, run_pipeline,
                    make_thesis_tables
examples/           01_clt_analysis.py  02_surrogate_prediction.py  03_optimize_custom.py
configs/            thesis.yaml (results above), default.yaml, quick.yaml (smoke test)
data/               laminate_dataset_v5.csv.gz, splits_v5.json, stress_test_v5.csv.gz,
                    experimental/benchmarks.json, example/
                    (laminate_dataset_v5_base = random designs, input of adaptive sampling)
models/             trained ensembles (*.pt) + training histories
results/            metrics tables, figures/, optimization/, adaptive/, experimental_validation.csv
docs/methodology.md equations, sampling, tolerances, models, metrics, validation, limitations
tests/              63 unit tests (closed-form CLT / buckling / Hashin checks, hygrothermal,
                    delamination, post-buckling, consistency)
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

Reproduce the thesis results (12-thread laptop): label the stored random designs with the
current physics (v5_base, ~10 min), run two rounds of adaptive sampling (v5, ~10 min), train,
evaluate and optimise (~1.5 h), then compare with the experiments:

```powershell
.venv\Scripts\python scripts\rebuild_thesis_data.py
```

```powershell
.venv\Scripts\python scripts\adaptive_sampling.py
```

```powershell
.venv\Scripts\python scripts\run_pipeline.py --config configs\thesis.yaml --skip-dataset
```

```powershell
.venv\Scripts\python scripts\validate_experiments.py --config configs\thesis.yaml
```

`configs/default.yaml` generates a fresh dataset from scratch into its own folders
(`data/laminate_dataset_default.csv.gz`, `models_default/`, `results_default/`), so it never
overwrites the thesis results.

Any config value can be overridden, e.g. switch off the hidden scatter
(`--set dataset.uncertainty=false`), the service environment (`dataset.environment=false`,
room temperature and dry) or delamination (`dataset.delamination=false`), change the
criterion (`dataset.criterion=tsai_wu`) or the buckling panel
(`"dataset.buckling_panel=[300,300]"`).

Library use:

```python
from laminate_surrogate import analyze_laminate, get_material, symmetric
from laminate_surrogate.materials import Environment
from laminate_surrogate.training import Surrogate, design_frame

lam = symmetric([0, 45, -45, 90], get_material("IM7/8552"))
env = Environment(T_service=70.0, moisture=1.0)            # hot / wet
truth = analyze_laminate(lam, N=[600, 150, 80], env=env)   # solver, nominal design
sur = Surrogate.load("models/cnn.pt")
pred = sur.predict(design_frame([lam], [600, 150, 80], env=env))  # surrogate estimate
print(truth["structural_sf"], pred["structural_sf"][0], truth["governing_mode"])
```

## Units

MPa, mm, N/mm (`N`, `A`), N·mm (`D`), °C, moisture in weight %, kg/m³, kg/m². Ply 0 is the
bottom ply. "Max displacement" is the largest relative in-plane displacement between
opposite corners of a 500 × 500 mm reference panel. Buckling and post-buckling use a
simply supported 200 × 200 mm panel; free-edge delamination is checked with a free edge
parallel to each principal load.

## Scope and limitations

Thin-plate CLT with an averaged-stress free-edge delamination model (one calibrated
boundary-layer length, no fracture mechanics), linear buckling of a simply supported panel
with an effective-width post-buckling estimate (no mode jumping, no skin–stiffener
interaction), linear-elastic hygrothermal residual stresses with Chamis degradation (no
viscoelastic relaxation, uniform moisture), ply-discount progressive failure without shear
nonlinearity or in-situ strengths, representative textbook material data and typical (not
process-specific) tolerances. The experimental comparison covers six published results, so
it supports, but does not prove, the models. The surrogate predicts the expected behaviour
of a manufactured specimen from nominal inputs, is weak on delamination and near regime
switches (residual cracking), and is valid only inside the sampled design space. Optimised
designs must be verified with the solver. See [docs/methodology.md](docs/methodology.md).

## Author

**alicankrdnz** · GitHub: [github.com/alicankrdnz](https://github.com/alicankrdnz)

Questions and feedback are welcome via GitHub issues.

## License

All rights reserved. The code, data and models are published for viewing only; any use,
copying, modification or redistribution requires written permission. See [LICENSE](LICENSE).
