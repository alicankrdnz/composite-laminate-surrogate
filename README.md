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

51,983 samples (40k random designs + 12k adaptively selected designs), 4 load cases per
design, **test set = 6,000 cases with stacking sequences never seen in training**.
Deep-learning rows are 3-network ensembles. All tables are in [`results/`](results),
figures in [`results/figures/`](results/figures).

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
| Structural safety factor | 0.956 / 11.1 % | **0.965 / 9.8 %** | 0.959 / 10.8 % | 0.938 / 12.4 % | 0.902 / 11.7 % | 0.675 / 38.4 % | −0.23 / 91 % |
| Material safety factor (FPF) | 0.953 / 10.7 % | **0.976 / 9.4 %** | 0.968 / 10.3 % | 0.951 / 12.6 % | 0.869 / 17.5 % | 0.625 / 28.3 % | 0.509 / 40.4 % |
| First-ply failure load | 0.944 / 10.7 % | **0.974 / 9.4 %** | 0.962 / 10.3 % | 0.939 / 12.6 % | 0.887 / 17.5 % | 0.716 / 27.5 % | 0.491 / 40.4 % |
| Last-ply failure load | 0.922 / 11.7 % | **0.961 / 9.3 %** | 0.948 / 11.2 % | 0.921 / 13.1 % | 0.854 / 18.6 % | 0.670 / 26.9 % | 0.498 / 38.6 % |
| Buckling load | **0.948** / 11.0 % | 0.918 / 11.4 % | 0.851 / 13.4 % | 0.627 / 16.5 % | 0.937 / **7.4 %** | 0.227 / 64 % | – |
| Max failure index (Hashin) | 0.942 / 14.7 % | **0.946 / 13.5 %** | 0.813 / 20.6 % | 0.873 / 21.3 % | 0.802 / 22.8 % | 0.520 / 35.6 % | 0.210 / 75 % |
| Max displacement | **0.994 / 3.8 %** | 0.990 / 5.0 % | 0.982 / 6.9 % | 0.978 / 7.9 % | 0.910 / 15.2 % | 0.731 / 28.5 % | 0.631 / 37.2 % |
| A11 | 0.994 / 3.5 % | 0.995 / **2.9 %** | **0.995** / 3.1 % | 0.980 / 5.1 % | 0.987 / 5.1 % | 0.869 / 15.2 % | 0.949 / 10.7 % |
| D11 | **0.991** / 6.1 % | 0.982 / 6.4 % | **0.991 / 5.8 %** | 0.958 / 10.4 % | **0.991** / 6.1 % | 0.832 / 24.3 % | 0.962 / 14.9 % |

![Model comparison, physical R²](results/figures/model_comparison_r2.png)

| Predicted vs. ground truth: structural safety factor | Error distribution: structural safety factor |
|---|---|
| ![](results/figures/pred_vs_true_structural_sf.png) | ![](results/figures/error_dist_structural_sf.png) |

### Ply level and critical ply

| model | σ1 R² | σ2 R² | τ12 R² | critical **orientation** correct | critical ply within 2 % / 5 % of min R |
|---|---|---|---|---|---|
| **Physics-informed** | **0.993** | **0.989** | **0.993** | 81.6 % | 66.9 % / 84.4 % |
| 1D CNN | 0.839 | 0.977 | 0.973 | **82.2 %** | **67.3 % / 84.7 %** |
| ResMLP | 0.259 | 0.850 | 0.719 | 63.0 % | 50.4 % / 66.7 % |
| MLP | 0.299 | 0.758 | 0.441 | 55.2 % | 43.3 % / 58.5 % |

With hidden ply misalignment and thickness scatter, plies of the same nominal orientation
are no longer exact ties: which one fails first is decided by noise the model cannot
see. The fair target is the critical *orientation*, not the exact ply index.

### Physical consistency (`results/physics_consistency_metrics.csv`, test set)

| model | LPF < FPF | Voigt violation (Ex > A11/h …) | SF·\|N\| vs FPF | load-scaling drift (N → 2N) | equilibrium error | z-symmetry error |
|---|---|---|---|---|---|---|
| ground truth (specimen) | 0 % | 0 % | – | – | 1.4 %* | 3.4 MPa* |
| **Physics-informed** | **0 %** | **0 %** | **0 %** | **0 %** | **6.9 %** | **0 MPa** |
| 1D CNN | 0 % | 18.5 % | 0 % | 0 % | 11.8 % | 4.5 MPa |
| ResMLP | 0 % | 32.9 % | 0 % | 0 % | 33.1 % | 21.5 MPa |
| MLP | 0 % | 28.7 % | 0 % | 0 % | 52.4 % | 23.5 MPa |
| Gradient Boosting | 15.6 % | 32.9 % | 10.2 % | 4.4 % | – | – |
| Random Forest | 0 % | 4.4 % | 9.5 % | 4.7 % | – | – |
| Linear Regression | 7.0 % | 10.8 % | 0 % | 7.2 % | – | – |

\* The real specimens are slightly unsymmetric and their thicknesses differ from nominal,
so the ground truth itself does not satisfy nominal equilibrium or symmetry exactly.

Every deep-learning surrogate here enforces load-independent stiffness, scale-invariant
failure loads, `SF = FPF/|N|`, linear strain and `LPF ≥ FPF` by construction. Only the
physics-informed hybrid also obeys the Voigt bound, equilibrium and mid-plane symmetry,
because its stiffness and stresses come from one shared compliance matrix.

### Robustness: held-out stress test (4,333 coupled / optimiser-found layups)

| model | SF median error | SF p95 error | critical orientation |
|---|---|---|---|
| 1D CNN | **10.7 %** | **39.6 %** | **89.0 %** |
| Physics-informed | 11.0 % | 45.0 % | 87.4 % |
| ResMLP | 11.9 % | 47.7 % | 77.5 % |
| MLP | 14.8 % | 53.2 % | 72.0 % |
| Gradient Boosting | 23.9 % | 77.8 % | – |

### Example laminates (CNN surrogate vs. nominal solver)

| case | structural SF (solver) | SF error | governing | critical ply orientation |
|---|---|---|---|---|
| Quasi-isotropic skin, uniaxial tension | 0.57 | −5.0 % | material | ✔ |
| Cross-ply, biaxial load | 0.44 | −1.4 % | material | ✔ |
| Torsion tube wall (±45), shear | 0.13 | +6.0 % | buckling | ✔ |
| FS monocoque side panel, combined | 0.61 | +10.9 % | buckling | ✔ |
| E-glass fairing, compression + shear | 0.04 | +2.3 % | buckling | ✔ |
| Kevlar impact layer, tension | 0.33 | +0.5 % | material | ✔ |

### Computational cost (CPU, 12-thread laptop)

| method | µs per design | vs. full solver |
|---|---|---|
| Solver: FPF (5 criteria) + residual stress + buckling | 8,498 | 2.1× |
| Solver: + progressive LPF | 17,926 | 1× |
| Physics-informed surrogate, batch of 10,000 | 165 | **109×** |
| 1D CNN surrogate, batch of 10,000 | 415 | 43× |
| Surrogate, single design | 12,500–15,300 | ~1× |

The surrogate pays off for **batched** evaluation. One-at-a-time inference is
dominated by preprocessing and ensemble overhead.

### Multi-objective optimisation (CNN surrogate)

IM7/8552, design load N = (600, 200, 100) N/mm, angles {0, ±45, 90}, ≤ 24 plies,
thickness ≤ 3.2 mm, displacement ≤ 3 mm, **structural** safety factor ≥ 1.5 (5 %
surrogate margin):

* 24,160 surrogate evaluations in **16.8 s**, vs. **51.9 s** for the same NSGA-II run driven
  by the solver (3.1×).
* **129 of 160** surrogate Pareto designs (81 %) satisfy all constraints when re-analysed
  with the solver. Mean error on the Pareto set: stiffness 2.1 %, failure load 7.7 %.
* The lightest solver-verified design from the surrogate run is 4.11 kg/m²; the
  solver-driven run finds 3.29 kg/m². With noisy labels and a safety margin the surrogate is
  **conservative near the constraint boundary**, so surrogate-driven designs should be
  refined with the solver.

| Weight vs. stiffness | Surrogate-driven vs. solver-driven Pareto sets |
|---|---|
| ![](results/figures/pareto_weight_vs_stiffness.png) | ![](results/figures/pareto_surrogate_vs_clt_driven.png) |

### Main findings

1. With realistic data the best surrogates reach R² ≈ 0.96–0.97 on safety factors and
   failure loads (median error ~10 %, of which ~6 % is irreducible specimen scatter).
2. The **1D CNN** is the most accurate on failure loads and safety factors. The
   **physics-informed hybrid** is the most accurate on ply stresses, buckling,
   displacement and bending stiffness, and the **only model with zero physical-law
   violations**.
3. Architectural constraints (load-free stiffness trunk, direction-only failure loads,
   `LPF = FPF·e^softplus`) remove several violation classes completely. Classical ML
   models violate them in 4–16 % of cases.
4. Adaptive sampling reduced the share of stress-test cases with > 10 % SF error from
   17.8 % to 3.0 % on the earlier idealised data
   ([`results/adaptive/adaptive_log.csv`](results/adaptive/adaptive_log.csv)). The
   selected designs are part of the current dataset.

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
data/               laminate_dataset_v3.csv.gz, splits_v3.json, stress_test_v3.csv.gz, example/
models/             trained ensembles (*.pt) + training histories
results/            metrics tables, figures/, optimization/, adaptive/
docs/methodology.md equations, sampling, tolerances, models, metrics, limitations
tests/              52 unit tests (closed-form CLT / buckling / Hashin checks, consistency)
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

Reproduce the thesis results (relabel the stored designs with the current physics, then
train, evaluate and optimise; ~1.5 h on a 12-thread laptop thanks to early stopping):

```powershell
.venv\Scripts\python scripts\run_pipeline.py --config configs\thesis.yaml --skip-dataset
```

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

Issues and pull requests are welcome.

## License

MIT, see [LICENSE](LICENSE).
