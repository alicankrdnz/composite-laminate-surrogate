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

54,171 samples: 39,418 random designs, 11,755 added by two rounds of general adaptive
sampling and 2,998 by one round of targeted sampling for the optimisation problem below.
4 load cases per design, service temperature −55…70 °C and moisture 0…M_max per sample,
**test set = 5,916 cases with stacking sequences never seen in training**. Specimens
whose matrix already cracks under the cure / conditioning stresses alone (first-ply
failure at zero load, 1.5 % of the generated rows, mostly Kevlar) are rejected.
Governing mode in the data: buckling 57 %, material 40 %, delamination 3 %.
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
| O'Brien A [45/−45/0/90]s, T300/5208 | delamination onset strain | 0.57 % | 0.58 % | +2 % *(calibration)* | 0.81 % | +43 % |
| O'Brien C [45/0/−45/90]s | delamination onset strain | 0.65 % | 0.62 % | −5 % | 0.97 % | +50 % |
| O'Brien B [0/45/−45/90]s | delamination onset strain | 0.73 % | 0.66 % | −10 % | 0.85 % | +17 % |
| Rail shear T300/976 [0₆/90₆]s | final failure Nxy | 117.1 N/mm | 95.0 N/mm | −19 % | 125.7 N/mm | +7 % |
| Starnes & Rouse panel C4 (compression) | buckling load | 259 N/mm | 240 N/mm | −7 % | – | – |
| Starnes & Rouse panel C4 (compression) | post-buckling collapse | 568 N/mm | 654 N/mm | +15 % | – | – |

* The solver also predicts the **delaminating interface** observed in all three O'Brien
  laminates (0/90 for A, −45/90 for B and C) and their ranking. The boundary-layer length
  of the free-edge model (0.5 × laminate thickness) was fitted to laminate A only;
  B and C are independent.
* Rail shear is conservative because the ply-discount model has no shear nonlinearity or
  in-situ strength. The C4 collapse is 15 % unconservative (effective-width estimate, no
  transverse-shear failure at the buckle nodal line). Published nonlinear FE analyses of
  the same tests are within 0–10 %.
* The C4 panel (508 × 171 mm) lies outside the surrogate's training space, so only the
  solver is compared. The surrogate's delamination predictions are its weakest output
  (see below) and over-predict the onset strain by 17–50 %.

![Validation against experiments](results/figures/experimental_validation.png)

**Independent FE check (Ansys ACP).** `scripts/acp_validation_package.py` writes, for three
IM7/8552 laminates (quasi-isotropic reference, the lightest feasible Pareto design and a
buckling-critical compression–shear panel), the ACP material card, ply tables, loads,
boundary conditions and the solver's expected ply stresses, residual stresses, reserve
factors (five criteria) and buckling factor, with a comparison template
(`results/acp_validation/`, instructions in its README).

### Accuracy in physical units (R² / median relative error)

| target | Physics-informed | 1D CNN | ResMLP | MLP | Grad. Boosting | Random Forest | Linear Reg. |
|---|---|---|---|---|---|---|---|
| Structural safety factor | 0.969 / 8.3 % | **0.978 / 7.7 %** | 0.958 / 8.5 % | 0.960 / 9.7 % | 0.882 / 12.0 % | 0.401 / 46.0 % | 0.377 / 49.4 % |
| Collapse safety factor (post-buckling) | 0.972 / 7.2 % | **0.981 / 6.4 %** | 0.969 / 7.5 % | 0.963 / 8.5 % | 0.883 / 13.3 % | 0.557 / 26.2 % | 0.561 / 32.8 % |
| Material safety factor (FPF) | 0.958 / 8.5 % | **0.981 / 7.3 %** | 0.974 / 8.9 % | 0.963 / 9.8 % | 0.852 / 18.1 % | 0.573 / 31.1 % | 0.586 / 37.4 % |
| First-ply failure load | 0.947 / 8.5 % | **0.977 / 7.3 %** | 0.966 / 8.9 % | 0.951 / 9.8 % | 0.861 / 17.4 % | 0.595 / 29.8 % | 0.503 / 37.4 % |
| Last-ply failure load | 0.918 / 11.1 % | **0.965 / 8.5 %** | 0.951 / 10.3 % | 0.938 / 11.2 % | 0.837 / 18.5 % | 0.604 / 29.0 % | 0.503 / 37.6 % |
| Inverse buckling load 1/N_cr (all cases) | 0.971 / **8.8 %** | **0.985** / 8.9 % | 0.977 / 9.5 % | 0.952 / 10.6 % | 0.975 / 10.2 % | 0.565 / 38.5 % | 0.284 / 50.7 % |
| Buckling load N_cr, buckling-governed cases | 0.946 / 7.9 % | **0.956 / 7.7 %** | ≪ 0 / 8.2 % | < 0 / 9.2 % | ≪ 0 / 8.8 % | 0.684 / 46.3 % | ≪ 0 / 52.0 % |
| Inverse delamination load 1/N_d (all cases) | 0.608 / 25.1 % | **0.620 / 21.4 %** | 0.489 / 26.7 % | 0.423 / 26.4 % | 0.067 / 34.5 % | < 0 / 37.0 % | 0.289 / 49.4 % |
| Delamination load N_d, delamination-governed | 0.381 / 35.6 % | **0.784 / 20.8 %** | < 0 / 30.9 % | 0.440 / 40.7 % | < 0 / 39.9 % | 0.542 / 44.7 % | ≪ 0 / 42.6 % |
| Max failure index (Hashin) | 0.923 / 18.2 % | **0.934 / 15.8 %** | 0.810 / 21.8 % | 0.827 / 22.6 % | 0.659 / 35.1 % | 0.358 / 56.9 % | 0.229 / 73.9 % |
| Max displacement | **0.987 / 3.2 %** | **0.987** / 4.5 % | 0.971 / 5.9 % | 0.887 / 7.2 % | 0.884 / 16.5 % | 0.670 / 29.9 % | 0.615 / 37.0 % |
| A11 | 0.996 / 2.7 % | **0.997 / 2.2 %** | 0.996 / 2.7 % | 0.993 / 3.5 % | 0.986 / 5.0 % | 0.880 / 14.4 % | 0.946 / 11.0 % |
| D11 | 0.990 / 5.5 % | **0.992 / 5.5 %** | 0.990 / **5.4 %** | 0.981 / 7.9 % | 0.991 / 6.0 % | 0.845 / 22.7 % | 0.964 / 15.0 % |

**How buckling and delamination are scored.** A laminate under pure tension does not
buckle, and a unidirectional laminate does not delaminate. The surrogates therefore predict
the **inverse loads 1/N_cr ≥ 0 and 1/N_d ≥ 0** (exactly 0 = never), and N_cr / N_d are
reported on the cases where that mode governs the structural safety factor. Over all cases
both span several orders of magnitude, so their physical-scale R² is dominated by a few
irrelevant, very large values; a single case where a model predicts "no buckling" for a
buckling-governed panel is enough to make the R² ≪ 0 (log-scale R² on buckling cases:
physics-informed 0.97, CNN 0.95, Gradient Boosting 0.92). **Delamination is the weakest
output** (median error 21–27 %): it depends on
interface-level stress gradients that a ply-sequence model resolves only coarsely, and it
governs only 3 % of the training samples.

![Model comparison, physical R²](results/figures/model_comparison_r2.png)

| Predicted vs. ground truth: structural safety factor | Error distribution: structural safety factor |
|---|---|
| ![](results/figures/pred_vs_true_structural_sf.png) | ![](results/figures/error_dist_structural_sf.png) |

### Ply level and critical ply

| model | σ1 R² | σ2 R² | τ12 R² | critical **orientation** correct | critical ply within 2 % / 5 % of min R |
|---|---|---|---|---|---|
| **Physics-informed** | **0.994** | **0.992** | **0.994** | **76.6 %** | 65.2 % / 83.1 % |
| 1D CNN | 0.887 | 0.980 | 0.977 | **76.6 %** | **65.5 % / 83.3 %** |
| ResMLP | < 0 | 0.880 | 0.782 | 52.9 % | 44.1 % / 58.8 % |
| MLP | 0.051 | 0.788 | 0.448 | 45.3 % | 37.3 % / 50.8 % |

With hidden ply misalignment and thickness scatter, plies of the same nominal orientation
are no longer exact ties: which one fails first is decided by noise the model cannot
see. The fair target is the critical *orientation*, not the exact ply index.

### Physical consistency (`results/physics_consistency_metrics.csv`, test set)

| model | LPF < FPF | Voigt violation (Ex > A11/h …) | SF·\|N\| vs FPF | failure index vs SF contradiction | load-scaling drift (N → 2N) | equilibrium error | z-symmetry error | residual-stress net force |
|---|---|---|---|---|---|---|---|---|
| ground truth (specimen) | 0 % | 0 % | – | 0 % | – | 1.4 %* | 3.4 MPa* | – |
| **Physics-informed** | **0 %** | **0 %** | **0 %** | **0 %** | **0 %** | **4.0 %** | **0 MPa** | **0 MPa** |
| 1D CNN | 0 % | 25.1 % | 0 % | 0 % | 0 % | 11.5 % | 4.9 MPa | – |
| ResMLP | 0 % | 28.0 % | 0 % | 0 % | 0 % | 30.7 % | 21.9 MPa | – |
| MLP | 0 % | 32.5 % | 0 % | 0 % | 0 % | 56.7 % | 20.8 MPa | – |
| Gradient Boosting | 24.4 % | 32.9 % | 11.0 % | 3.6 % | 3.9 % | – | – | – |
| Random Forest | 0 % | 3.8 % | 9.6 % | 1.3 % | 4.4 % | – | – | – |
| Linear Regression | 16.7 % | 11.2 % | 0 % | 2.3 % | 3.7 % | – | – | – |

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

### Robustness: held-out stress test (4,278 coupled / optimiser-found layups)

| model | SF median error | SF p95 error | structural SF median error | critical orientation |
|---|---|---|---|---|
| Physics-informed | 10.2 % | **33.8 %** | **8.9 %** | 83.7 % |
| 1D CNN | **10.1 %** | 37.6 % | 9.0 % | **84.4 %** |
| ResMLP | 11.5 % | 40.5 % | 10.0 % | 71.6 % |
| MLP | 14.1 % | 51.3 % | 11.7 % | 64.4 % |
| Gradient Boosting | 28.2 % | 99.2 % | 15.3 % | – |

### Example laminates (1D CNN surrogate vs. nominal solver)

| case | structural SF (solver) | SF error | governing | critical ply orientation |
|---|---|---|---|---|
| Quasi-isotropic skin, uniaxial tension | 0.38 | −2.9 % | material | ✔ |
| Cross-ply, biaxial load | 0.21 | +17.5 % | material | ✔ |
| Torsion tube wall (±45), shear | 0.13 | +8.6 % | buckling | ✔ |
| FS monocoque side panel, combined | 0.61 | −4.6 % | buckling | ✔ |
| E-glass fairing, compression + shear | 0.04 | +5.8 % | buckling | ✔ |
| Kevlar impact layer, tension (21 °C, 1 % moisture) | 1.15 | +2.0 % | material | ✔ |

All at 21 °C. The Kevlar laminate is moisture-conditioned: bone-dry at room temperature
its plies already crack under the cure stresses (first-ply failure at zero load, an
invalid design), which is why Kevlar/epoxy is used conditioned or with a lower-shrinkage
resin.

### Computational cost (CPU, 12-thread laptop)

| method | µs per design | vs. full solver |
|---|---|---|
| Solver: FPF (5 criteria) + residual stress + buckling + delamination | 10,756 | 1.8× |
| Solver: + progressive LPF | 19,610 | 1× |
| MLP surrogate, batch of 10,000 | 50 | **390×** |
| Physics-informed surrogate, batch of 10,000 | 173 | 114× |
| 1D CNN surrogate, batch of 10,000 | 428 | 46× |
| Surrogate, single design | 7,200–15,500 | 1.3–2.7× |

The surrogate pays off for **batched** evaluation. One-at-a-time inference is
dominated by preprocessing and ensemble overhead.

### Multi-objective optimisation (1D CNN surrogate)

IM7/8552, design load N = (600, 200, 100) N/mm, 21 °C dry, angles {0, ±45, 90}, ≤ 24
plies, thickness ≤ 3.2 mm, displacement ≤ 3 mm, **structural** safety factor ≥ 1.5
(material, buckling and delamination; 5 % surrogate margin). Designs whose plies crack
under the cure stresses alone are rejected by an exact solver check (no load, ~0.5 ms per
new layup): they are absent from the training data, so the surrogate cannot recognise
them. Every surrogate Pareto design and the whole final population are re-analysed with
the solver.

**Targeted sampling makes the surrogate usable for this problem**
([`scripts/targeted_sampling.py`](scripts/targeted_sampling.py),
[`results/adaptive/targeted_sampling.json`](results/adaptive/targeted_sampling.json)).
The final NSGA-II populations of the surrogate on this problem and on 11 neighbouring
problems, plus 3,000 random layups of its design space, were labelled with the solver
(4,920 labels, a fifth of one solver-driven NSGA-II run); 3,000 of them (70 %
worst-predicted) were added and the ensembles fine-tuned. A **control run** fine-tuned the
same starting model for the same number of epochs without the targeted rows:

| surrogate used by NSGA-II | test structural SF R² / median error | solver-feasible Pareto designs | solver-feasible designs in final population | lightest verified design |
|---|---|---|---|---|
| before targeted sampling | 0.961 / 8.4 % | 3 / 31 | 17 / 160 | 4.94 kg/m² |
| control (extra training, no targeted data) | 0.978 / 7.7 % | 0 / 1 | 0 / 160 | – |
| **after targeted sampling** | **0.978 / 7.7 %** | **36 / 54** | **105 / 160** | **4.52 kg/m²** |
| solver-driven NSGA-II (reference) | – | 37 / 37 | – | 4.52 kg/m² |

* The test-set accuracy is the same with and without the targeted rows: the general
  improvement comes from the cleaned data and the extra training. The **optimisation**
  only works with the targeted rows: the surrogate-driven run then finds the same lightest
  design as the solver-driven run, in 24.3 s instead of 120.3 s (4.9×, including the
  exact cure-cracking check below).
* The 18 infeasible Pareto designs are all lighter (4.11 kg/m²) or marginal: the surrogate
  still over-predicts the safety factor of the selected designs by 21 % on average (it is
  unbiased on the targeted rows themselves, 0.5 %). This is the optimiser's selection
  effect: it searches for exactly the designs the model over-rates. Surrogate-driven
  designs must therefore always be verified with the solver; checking the whole final
  population costs ~1 s.

**Uncertainty penalty (tested before targeted sampling, off by default).**
`optimization.uncertainty_z` replaces the surrogate constraints by the conservative bounds
SF·e^(−z·s) and d·e^(+z·s), where s is the spread of log(prediction) over the 3 ensemble
members (optionally with a floor s₀). `uncertainty_z: auto` calibrates z on the held-out
stress test, cutting the share of over-predicted safety factors there from 39 % to 10 %
(z = 1.47). In the optimisation it did **not** help
([`uncertainty_penalty_study.csv`](results/optimization/uncertainty_penalty_study.csv)):

| setting | surrogate Pareto designs | solver-feasible (Pareto) | solver-feasible (final population) |
|---|---|---|---|
| no penalty (default) | 31 | **3** | **17** |
| spread penalty, z = 1.47 | 10 | 1 | – |
| spread with floor s₀ = 0.128, z = 0.90 | 0 | 0 | 7 |
| same, without the fixed 5 % margin | 8 | 0 | 5 |

The ensemble spread correlates only weakly with the error (Spearman 0.18). The optimiser
moves into regions where all members agree but are wrong together (spread 0.5–6 % on the
Pareto set vs. 13 % median on the stress test). With a floor it cannot escape that way, but
the bias in the selected region (~20 %) exceeds any margin calibrated on general data, so
the penalty only removes designs. Targeted sampling (above) addresses the cause instead.

| Weight vs. stiffness | Surrogate-driven vs. solver-driven Pareto sets |
|---|---|
| ![](results/figures/pareto_weight_vs_stiffness.png) | ![](results/figures/pareto_surrogate_vs_clt_driven.png) |

### Main findings

1. The solver reproduces the published experiments within −19 % … +15 %, including the
   delaminating interface of every O'Brien laminate (one calibration point, five
   independent validation points).
2. With realistic data the best surrogates reach R² ≈ 0.96–0.98 on material, structural
   and collapse safety factors (median error 6–9 %, of which ~6 % is irreducible specimen
   scatter). Free-edge delamination is much harder (R² ≈ 0.6, median error 21–27 %).
3. The **1D CNN** is the most accurate on safety factors, failure loads and delamination.
   The **physics-informed hybrid** is the most accurate on ply stresses and the stress-test
   tail (p95), and is the only model that passes every consistency check above.
4. Architectural constraints remove whole classes of physical violations; classical ML
   models violate them in 1–24 % of cases.
5. **General adaptive sampling** (two rounds of 6,000 rows found by attacking 30 random
   design problems) lowered the stress-test structural-SF median error from 13.1 % to
   10.4 % and the p95 error from 57.2 % to 41.0 % without degrading the test set
   ([`results/adaptive/adaptive_log.csv`](results/adaptive/adaptive_log.csv)).
6. Good average accuracy is not enough for optimisation: the optimiser selects the designs
   the model over-rates. An ensemble-spread penalty did not fix this; **targeted sampling**
   of the optimisation problem did (0 → 36 feasible Pareto designs vs. a control with the
   same training effort), and solver verification of the final population remains
   necessary.
7. **Defining failure consistently matters.** Counting only further fibre failures in
   laminates already cracked by cure stresses made a cold, dry Kevlar laminate look 3.4×
   safer than the same laminate when moist and intact; treating cure cracking as first-ply
   failure at zero load removed this and the largest displacement outliers
   (R² of displacement 0.81 → 0.99, of max strain 0.29 → 0.99).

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
scripts/            generate_dataset, rebuild_thesis_data, adaptive_sampling, targeted_sampling,
                    train_and_evaluate, validate_examples, validate_experiments,
                    optimize_laminate, run_pipeline, make_thesis_tables, acp_validation_package
examples/           01_clt_analysis.py  02_surrogate_prediction.py  03_optimize_custom.py
configs/            thesis.yaml (results above), default.yaml, quick.yaml (smoke test)
data/               laminate_dataset_v6.csv.gz, splits_v6.json, stress_test_v5.csv.gz,
                    experimental/benchmarks.json, example/
                    (v5_base = random designs, v5 = + general adaptive sampling,
                    v6 = + targeted sampling)
models/             trained ensembles (*.pt) + training histories
results/            metrics tables, figures/, optimization/, adaptive/, acp_validation/,
                    experimental_validation.csv
docs/methodology.md equations, sampling, tolerances, models, metrics, validation, limitations
tests/              65 unit tests (closed-form CLT / buckling / Hashin checks, hygrothermal,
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

Reproduce the thesis results (12-thread laptop, ~2.5 h): label the stored random designs
with the current physics (v5_base), run two rounds of adaptive sampling (v5), train on v5,
add targeted samples for the optimisation problem and fine-tune (v6), then re-evaluate,
run the examples and the optimisation, and compare with the experiments. `configs/thesis.yaml` points to v6, so the
training step overrides the data paths:

```powershell
.venv\Scripts\python scripts\rebuild_thesis_data.py
```

```powershell
.venv\Scripts\python scripts\adaptive_sampling.py
```

```powershell
.venv\Scripts\python scripts\train_and_evaluate.py --config configs\thesis.yaml --set paths.dataset=data/laminate_dataset_v5.csv.gz paths.splits=data/splits_v5.json
```

```powershell
.venv\Scripts\python scripts\targeted_sampling.py --config configs\thesis.yaml
```

```powershell
.venv\Scripts\python scripts\train_and_evaluate.py --config configs\thesis.yaml --eval-only
```

```powershell
.venv\Scripts\python scripts\run_pipeline.py --config configs\thesis.yaml --skip-dataset --skip-training
```

```powershell
.venv\Scripts\python scripts\validate_experiments.py --config configs\thesis.yaml
```

(The published models were fine-tuned once more for 20 epochs after the cure-cracked
rows were removed from v6; on a fresh run the rows are never generated.)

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
of a manufactured specimen from nominal inputs, is weak on delamination, is valid only
inside the sampled design space and only for designs that do not crack in cure (check this
with `analysis.residual_cracking`, as the optimiser does). Optimised designs must be verified with the solver. See [docs/methodology.md](docs/methodology.md).

## Author

**alicankrdnz** · GitHub: [github.com/alicankrdnz](https://github.com/alicankrdnz)

Questions and feedback are welcome via GitHub issues.

## License

All rights reserved. The code, data and models are published for viewing only; any use,
copying, modification or redistribution requires written permission. See [LICENSE](LICENSE).
