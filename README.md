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

<!-- RESULTS -->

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
tests/                 30 unit tests (closed-form CLT checks, failure criteria, pipeline)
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

The full run (default config) took ~TOTAL_MIN min on a 12-thread laptop CPU. Stages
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
