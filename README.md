# Deep-Learning Surrogate Modelling for Composite Laminate Failure Prediction and Optimisation

A research-oriented, fully local Python framework that

1. analyses composite laminates with **Classical Laminate Theory** and four lamina
   **failure criteria** (maximum stress, maximum strain, Tsai-Hill, Tsai-Wu),
   including first-ply failure and a ply-discount **progressive (last-ply) failure** analysis;
2. generates a **physically consistent synthetic dataset** (40,000 laminate / load
   cases by default) from that solver;
3. trains and compares **deep-learning surrogates** (MLP, residual MLP, 1D CNN over
   the stacking sequence, and a physics-informed hybrid) against **Linear Regression, Random Forest and Gradient
   Boosting**, with a leakage-free split on stacking sequences;
4. drives a **NSGA-II multi-objective optimiser** with the surrogate and
   **re-verifies every Pareto design with the CLT solver**.

> **Ground truth vs. surrogate.** The CLT solver (`clt.py`, `failure.py`,
> `analysis.py`) never imports any ML code. Every figure and table labels values as
> *CLT (ground truth)* or *surrogate*. Surrogate predictions are estimates and are
> only reported as verified after re-analysis with the solver.

## Results (default configuration)

All numbers are on the **held-out test set: 6,000 cases whose stacking sequences
never appear in training or validation** (1,279 unique sequences). Deep-learning
rows are 3-network ensembles unless marked otherwise. Full tables are in
[`results/`](results), figures in [`results/figures/`](results/figures).

### Surrogate accuracy

R² in transformed space (log for positive quantities, asinh for the signed
Tsai-Wu index), which measures relative accuracy across orders of magnitude, and
median relative error in physical units:

| target | Physics-informed | 1D CNN | ResMLP | MLP | Gradient Boosting | Random Forest | Linear Regression |
|---|---|---|---|---|---|---|---|
| Max failure index (Tsai-Wu) | **0.9989** / 2.5 % | 0.9986 / 4.3 % | 0.9922 / 11.6 % | 0.9863 / 15.5 % | 0.9500 / 25.7 % | 0.8418 / 41.6 % | 0.6406 / 85.0 % |
| First-ply failure load | **0.9988** / 1.6 % | 0.9983 / 2.0 % | 0.9866 / 5.7 % | 0.9837 / 7.0 % | 0.9361 / 13.6 % | 0.7880 / 26.7 % | 0.6558 / 38.4 % |
| Safety factor | **0.9993** / 1.6 % | 0.9990 / 2.0 % | 0.9917 / 5.9 % | 0.9892 / 7.5 % | 0.9617 / 14.3 % | 0.8635 / 27.4 % | 0.7932 / 38.4 % |
| Last-ply failure load (progressive) | 0.9709 / 7.0 % | **0.9895** / 4.6 % | 0.9681 / 9.7 % | 0.9651 / 11.0 % | 0.8990 / 17.1 % | 0.7564 / 30.7 % | 0.6395 / 37.5 % |
| A11 (extensional stiffness) | 0.9991 / 1.6 % | **0.9997** / 0.8 % | 0.9989 / 1.6 % | 0.9971 / 2.8 % | 0.9912 / 5.0 % | 0.9150 / 15.1 % | 0.9584 / 9.9 % |
| D11 (bending stiffness) | **0.9994** / 3.1 % | 0.9993 / 3.1 % | 0.9987 / 4.1 % | 0.9963 / 7.2 % | 0.9978 / 5.8 % | 0.9634 / 23.5 % | 0.9856 / 14.6 % |
| Max displacement | **0.9991** / 1.7 % | 0.9974 / 1.7 % | 0.9897 / 4.7 % | 0.9868 / 6.4 % | 0.9507 / 14.8 % | 0.8617 / 27.3 % | 0.8285 / 34.7 % |

![Model comparison](results/figures/model_comparison_r2.png)

| Predicted vs. CLT: first-ply failure load | Error distribution: first-ply failure load |
|---|---|
| ![](results/figures/pred_vs_true_fpf_load.png) | ![](results/figures/error_dist_fpf_load.png) |

Accuracy holds across all materials, ply counts (4–24) and load types
(median FPF-load error 1.3–2.7 %, see
[`generalisation_breakdown_physics.csv`](results/generalisation_breakdown_physics.csv)).

### Ply-level stresses and critical ply

| model | σ1 R² | σ2 R² | τ12 R² | critical ply exact | within 2 % of true min R | within 5 % |
|---|---|---|---|---|---|---|
| **Physics-informed** | **0.998** | **0.998** | **0.999** | **98.3 %** | **99.6 %** | **99.9 %** |
| Physics-informed, single network | 0.998 | 0.998 | 0.998 | 97.9 % | 99.6 % | 99.9 % |
| 1D CNN | 0.995 | 0.996 | 0.996 | 95.3 % | 98.7 % | 99.6 % |
| 1D CNN, single network | 0.987 | 0.992 | 0.992 | 94.4 % | 98.2 % | 99.3 % |
| ResMLP | 0.26 | 0.948 | 0.923 | 81.1 % | 86.1 % | 90.5 % |
| MLP | 0.15 | 0.906 | 0.805 | 78.6 % | 83.6 % | 88.3 % |
| MLP before the critical-ply changes¹ | – | – | – | 75.3 % | 80.8 % | 86.3 % |

¹ Single MLP trained with the plain ply loss and no critical-ply head.

"Within 2 %" counts a prediction as correct when the chosen ply's true strength
ratio is within 2 % of the true minimum. Orientations closer than the ±3 % material
scatter are physically indistinguishable. Three changes drove the improvement: a
ply loss weighted towards the weakest plies, a critical-ply classification head,
and the architecture (the CNN's ply-wise convolutions and the hybrid's exact ply
mechanics). The flattened MLPs predict per-slot fibre stress σ1 poorly. The
architectures that treat plies as a sequence do not have this problem.

### Example laminates (physics-informed surrogate vs. CLT)

| case | material | SF (CLT) | SF error | FPF load error | LPF load error | critical ply orientation |
|---|---|---|---|---|---|---|
| Quasi-isotropic skin, uniaxial tension | IM7/8552 | 0.92 | +1.3 % | +1.3 % | −2.7 % | ✔ |
| Cross-ply, biaxial load | T300/5208 | 1.26 | −3.6 % | −3.6 % | −34.7 % | ✔ |
| Torsion tube wall (±45), shear | AS4/3501-6 | 1.57 | +1.4 % | +1.4 % | −11.4 % | ✔ |
| FS monocoque side panel, combined | IM7/8552 | 1.41 | −1.7 % | −1.7 % | −3.7 % | ✔ |
| E-glass fairing, compression + shear | E-glass/epoxy | 1.43 | +2.5 % | +2.5 % | +2.0 % | ✔ |
| Kevlar impact layer, tension | Kevlar49/epoxy | 1.67 | −4.1 % | −4.1 % | +9.8 % | ✔ |

First-ply quantities are within ±4.1 % of CLT. The progressive last-ply failure
load is the hardest target (up to −35 % on the cross-ply case), so it should
always be verified with the solver.

| Ply stresses (FS side panel) | Failure index vs. load |
|---|---|
| ![](results/figures/example_4_ply_stresses.png) | ![](results/figures/example_4_fi_vs_load.png) |

### Computational cost (CPU, 12-thread laptop)

| method | µs per design | vs. CLT + progressive |
|---|---|---|
| CLT: first-ply failure (4 criteria) | 1,211 | 4.6× |
| CLT: first-ply + progressive last-ply failure | 5,608 | 1× |
| Physics-informed surrogate, batch of 10,000 | 119 | **47×** |
| 1D CNN surrogate, batch of 10,000 | 624 | 9× |
| Physics-informed surrogate, single design | 15,230 | 0.4× |

The surrogate pays off for **batched** evaluation. One-at-a-time inference is
dominated by preprocessing and ensemble overhead and is slower than CLT. CLT is
an analytical, cheap solver, so these speed-ups are modest. The same pipeline
becomes much more valuable when the ground truth comes from an expensive
analysis (FE, progressive damage, buckling). Timings vary by about ±50 % between
runs on a laptop.

### Multi-objective optimisation

IM7/8552, design load N = (800, 300, 150) N/mm, angles {0, ±45, 90}, ≤ 24 plies,
thickness ≤ 3.2 mm, displacement ≤ 3 mm, safety factor ≥ 1.5 (5 % surrogate
margin), population 160 × 150 generations:

* 24,160 surrogate evaluations in **13.3 s** vs. **30.9 s** for the same NSGA-II
  run driven directly by CLT (2.3×).
* **136 of 137** surrogate Pareto designs satisfy all constraints when re-analysed
  with CLT. Mean surrogate error on the Pareto set: stiffness 1.2 %, failure load
  3.3 %, displacement 3.9 %.
* Both runs find the same lightest feasible design, 2.47 kg/m²
  (e.g. `[45/-45/45/0/45/0]s`, CLT safety factor 1.90), and the
  surrogate-driven Pareto front overlaps the CLT-driven one.

| Weight vs. stiffness | Surrogate-driven vs. CLT-driven Pareto sets |
|---|---|
| ![](results/figures/pareto_weight_vs_stiffness.png) | ![](results/figures/pareto_surrogate_vs_clt_driven.png) |

### Known limitation: optimisers find the surrogate's weak spots

Test-set accuracy is measured on *randomly sampled* layups. An optimiser instead
searches for extremes, and it can drive designs into regions that random sampling
rarely covers. The clearest case is **unbalanced layups with many plies at the
same +θ** (strong shear–extension coupling A16):

| layup (T300/5208, N = 600, 0, 200 N/mm) | CLT safety factor | 1D CNN error | physics-informed error |
|---|---|---|---|
| `[30/-30]5s` (balanced) | 1.30 | −1.2 % | −1.6 % |
| `[0/45/-45/90/0/45/-45/90/0/0]s` (balanced) | 1.24 | +1.0 % | −0.8 % |
| `[30]10s` (unbalanced) | 1.14 | −24.5 % | −1.5 % |
| `[0/30]5s` (unbalanced) | 3.08 | −34.6 % | **+25.9 %** |

Disagreement between ensemble members does *not* reliably flag these cases:
for `[0/30]5s` the physics-informed members differ by only 1.8 %. That is why
**every optimised design is re-verified with CLT**, and only CLT-feasible designs
should be used. Practical mitigations already in the framework:

* `optimization.balanced: true` (or `DesignProblem(balanced=True)`) adds an exact,
  geometry-only constraint A16 = A26 = 0, the usual aerospace design rule. It keeps
  the search where the surrogates are accurate (example 3: 21/21 Pareto designs
  CLT-feasible).
* A 5 % safety margin is applied to surrogate-predicted constraints, and a validity
  constraint keeps the load inside the training range.

Natural next steps are adaptive sampling (add CLT-labelled optimiser designs to
the training set and retrain) and coupling-aware sampling of the stacking sequences.

## Project structure

```
laminate_surrogate/            # the library
  materials.py      (1) material database + micromechanics-based Vf variation
  laminate.py       (2) laminate definition and random configuration generator
  clt.py            (3) CLT solver: Q, Q̄, A/B/D, mid-plane strains, ply stresses
  failure.py        (4) max stress, max strain, Tsai-Hill, Tsai-Wu (FI, strength ratio, mode)
  analysis.py       (4) FPF, safety factor, critical ply, progressive LPF, load sweeps
  dataset.py        (5) synthetic dataset generator (parallel, reproducible, expandable)
  preprocessing.py  (6) features, target transforms, stacking-sequence group split
  models.py         (7) MLP, ResMLP, 1D-CNN and physics-informed hybrid surrogates (PyTorch)
  training.py       (8) training (weighted ply loss, critical-ply head), ensembles, Surrogate wrapper
  evaluation.py     (9) baselines (scikit-learn), metrics, critical-ply accuracy
  optimization.py   (10) NSGA-II, constraints, CLT verification
  visualization.py  (11) engineering plots
  config.py             YAML configuration with command-line overrides
scripts/                       # reproducible experiment stages
  generate_dataset.py  train_and_evaluate.py  validate_examples.py  optimize_laminate.py
  run_pipeline.py      # all stages
examples/              (12) 01_clt_analysis.py  02_surrogate_prediction.py  03_optimize_custom.py
configs/               default.yaml (full run), quick.yaml (2-minute smoke test)
data/                  laminate_dataset.csv.gz, splits.json, example/ (500-row sample)
models/                trained weights (*.pt) + training histories
results/               metrics tables, figures/, optimization/
docs/methodology.md    equations, sampling, model and validation details, limitations
tests/                 31 unit tests (closed-form CLT checks, failure criteria, pipeline)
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

```powershell
.venv\Scripts\python scripts\run_pipeline.py
```

The full run (default config) needs about 3 hours of CPU time on a 12-thread laptop, most of it for the 1D-CNN ensemble. Set `training.ensemble_size: 1` for roughly 1 hour. `train_and_evaluate.py --eval-only` re-evaluates the saved weights without training. Stages
can be run individually, and any config value can be overridden:

```powershell
.venv\Scripts\python scripts\generate_dataset.py --set dataset.n_configs=20000
.venv\Scripts\python scripts\generate_dataset.py --expand 5000
.venv\Scripts\python scripts\train_and_evaluate.py --archs cnn mlp
.venv\Scripts\python scripts\optimize_laminate.py --set optimization.material=T300/5208 "optimization.load=[1000,0,300]"
```

Library use:

```python
from laminate_surrogate import analyze_laminate, get_material, symmetric
from laminate_surrogate.training import Surrogate, design_frame

lam = symmetric([0, 45, -45, 90], get_material("IM7/8552"))
truth = analyze_laminate(lam, N=[600, 150, 80])          # CLT ground truth
sur = Surrogate.load("models/cnn.pt")
pred = sur.predict(design_frame([lam], [600, 150, 80]))   # surrogate estimate
print(truth["fpf_load"], pred["fpf_load"][0])
```

## Units

MPa (moduli, stresses, strengths), mm (thickness, displacement), N/mm (line loads
`Nx, Ny, Nxy`, `A`), N·mm (`D`), kg/m³ (density), kg/m² (areal mass). Ply 0 is the
bottom ply. "Max displacement" is the far-corner in-plane displacement of a
500 × 500 mm reference panel under the computed mid-plane strain.

## Scope and limitations

Thin-laminate CLT with in-plane loads, symmetric laminates, linear-elastic plies,
no interlaminar/free-edge stresses, buckling or hygrothermal effects; ply-discount
progressive failure is an engineering estimate; material data are representative
textbook values, not certified allowables. The surrogate is valid only inside the
sampled design space and the optimiser enforces that. See
[docs/methodology.md](docs/methodology.md) for details.

## Author

**alicankrdnz** · GitHub: [github.com/alicankrdnz](https://github.com/alicankrdnz)

Issues and pull requests are welcome.

## License

MIT, see [LICENSE](LICENSE).
