# Methodology

This document describes the physics, the data-generation protocol, the learning
set-up and the validation procedure. Equations use the notation of Jones,
*Mechanics of Composite Materials*, and Daniel & Ishai, *Engineering Mechanics of
Composite Materials*.

## 1. Classical Laminate Theory (`laminate_surrogate/clt.py`)

**Lamina.** Plane-stress, orthotropic, linear elastic. On-axis reduced stiffness

```
Q11 = E1/(1-ν12ν21)   Q22 = E2/(1-ν12ν21)   Q12 = ν12E2/(1-ν12ν21)   Q66 = G12
```

**Rotation.** `Q̄(θ)` follows from the standard fourth-order transformation
(explicit `m⁴, m²n², …` formulas, `m = cos θ`, `n = sin θ`). Strains are
engineering strains; global→local strain and local→global stress rotations are
implemented separately and tested against each other (`σ_xy = Q̄ ε_xy`).

**Laminate.** Ply `k` occupies `z_{k-1} ≤ z ≤ z_k`, ply 0 at the bottom
(`z = -h/2`).

```
A = Σ Q̄_k (z_k − z_{k−1})      B = ½ Σ Q̄_k (z_k² − z_{k−1}²)      D = ⅓ Σ Q̄_k (z_k³ − z_{k−1}³)
[N; M] = [[A, B], [B, D]] [ε⁰; κ]
```

The 6×6 system is solved directly; ply strains `ε(z) = ε⁰ + zκ` are evaluated at
the bottom and top surface of every ply. Effective in-plane constants use the
inverse of `A` (`Ex = 1/(h a11)` …), flexural moduli use the inverse of `D`.

**Verification** (`tests/test_clt.py`): isotropic plate (`A11 = Eh/(1−ν²)`,
`D11 = Eh³/12(1−ν²)`), rotation invariants, in-plane isotropy of `[0/±45/90]s`,
`B = 0` for symmetric and `B11 = −B22` for `[0/90]` laminates, force equilibrium
`Σ σ_k t_k = N`, and the pure-bending curvature.

## 2. Failure criteria (`laminate_surrogate/failure.py`)

| criterion | failure index `FI` (fail when ≥ 1) | strength ratio `R` |
|---|---|---|
| Maximum stress | `max(σ1/X, σ2/Y, |τ12|/S)` (X, Y sign dependent) | `1/FI` |
| Maximum strain | `max(ε1/ε1u, ε2/ε2u, |γ12|/γ12u)`, `εu = strength/modulus` | `1/FI` |
| Tsai-Hill | `(σ1/X)² − σ1σ2/X² + (σ2/Y)² + (τ12/S)²` | `1/√FI` |
| Tsai-Wu | `F1σ1 + F2σ2 + F11σ1² + F22σ2² + F66τ12² + 2F12σ1σ2`, `F12 = −½√(F11F22)` | positive root of `aR² + bR − 1 = 0` |

`R` is the factor by which the applied load can be scaled before the ply reaches
its failure surface (exact for all four criteria because CLT is linear). The
failure mode (fibre vs. matrix) is assigned from the dominant maximum-stress ratio.

**First-ply failure.** `SF = min_k R_k`, `FPF load = SF · |N|`, critical ply
`= argmin_k R_k` (the first of several plies with identical orientation, which
carry identical in-plane stresses).

**Progressive failure / last-ply failure** (`analysis.progressive_failure`).
Ply-discount method under proportional loading:

1. Solve, compute `R_k` for intact plies (selected criterion) and the fibre-only
   ratio `X/|σ1|` for matrix-cracked plies.
2. Raise the load factor to the smallest `R`, mark those plies failed: matrix
   mode → `E2, G12, ν12 × 10⁻³`; fibre mode (or second failure) → all moduli `× 10⁻³`.
3. Re-assemble `ABD` and repeat. Ultimate failure when every ply has failed in
   the fibre mode or when the mid-plane strain at the current load exceeds 5 %
   (stiffness collapse). The last load factor reached is the LPF factor.

Tested: uniaxial tension/compression/transverse/shear strengths are recovered
exactly by all criteria, `FI(R·σ) = 1`, `[0/90]s` LPF ≈ `Xt · t₀`.

## 3. Synthetic dataset (`laminate_surrogate/dataset.py`)

| quantity | sampling |
|---|---|
| material | uniform over 5 systems (T300/5208, AS4/3501-6, IM7/8552, E-glass/epoxy, Kevlar49/epoxy) |
| fibre volume fraction | uniform in a constituent-specific range (e.g. 0.50–0.68 for IM7) |
| lamina moduli & strengths | nominal values × micromechanics ratio (ROM / Halpin-Tsai) × ±3 % batch scatter |
| ply thickness | uniform 0.10–0.30 mm |
| stacking | symmetric, 4–24 plies, angles from {0, ±15, ±30, ±45, ±60, ±75, 90}; 50 % balanced |
| load case | uniaxial x, uniaxial y, pure shear, biaxial or general (Nx, Ny, Nxy), random sign |
| load magnitude | average laminate stress `|N|/h` log-uniform in 20–800 MPa |

Each configuration is analysed under 4 load cases (10,000 × 4 = 40,000 rows).
Every material is checked for thermodynamic admissibility (`|ν12| < √(E1/E2)`),
and the dataset is checked for positive-definite `A`, `LPF ≥ FPF`, etc. Rows with
non-finite outputs are rejected (none in practice).

**Leakage control.** The split (70/15/15 %) is made on the *stacking-sequence
signature*: every row with the same half-stack (regardless of material, ply
thickness or load) goes to the same subset. All four load cases of a laminate
and all repeated short sequences therefore stay together, and the test set
measures generalisation to **unseen stacking sequences**.

## 4. Surrogate models (`laminate_surrogate/models.py`)

Inputs (never solver outputs): per-ply `cos2θ, sin2θ, cos4θ, sin4θ`, presence
mask, normalised position `z/h`, relative thickness; scalars: log moduli and
strengths, ν12, Vf, ρ, t, n, log h, `N`, `N/h`, log|N|. The double-angle
encoding is the natural basis of `Q̄(θ)` (lamination-parameter trigonometry) and
removes the 0°/180° ambiguity.

Outputs (multi-task, one network): 15 scalar targets (`fi_max`, safety factor,
FPF load, LPF load, Ex, Ey, Gxy, A11, A22, A66, D11, D22, D66, max strain,
max displacement), 4 per-ply targets (σ1, σ2, τ12, log R) and one per-ply
**critical-ply logit**. Positive, heavy-tailed targets are log-transformed, the
signed Tsai-Wu index uses asinh, ply stresses use `asinh(σ/50 MPa)`; everything
is standardised on the training set.

| model | idea |
|---|---|
| MLP | 4 hidden layers (512-512-512-256, SiLU, dropout 0.05) on flattened inputs |
| ResMLP | 4 pre-norm residual blocks, width 384 |
| 1D CNN | residual dilated convolutions along the stack + masked mean/max pooling fed back to every ply (mirrors `A = Σ Q̄_k t_k`, `D = Σ Q̄_k z_k² t_k`) |
| Physics-informed hybrid | ResMLP trunk that predicts only the load-independent in-plane compliance; ply stresses, strength ratios and failure quantities follow in closed form (below) |

**Loss.** For every network

```
L = MSE(scalar) + 0.5 · weighted masked MSE(ply) + 0.1 · CE(critical ply)
```

* *Weighted ply loss*: ply `k` gets weight `1 + 4·exp(−(ln R_k − ln R_min)/0.05)`,
  so plies within a few percent of the weakest ply count up to 5× more. This
  is where accuracy decides which ply is critical.
* *Critical-ply cross-entropy*: softmax over the plies of a laminate; the
  target is uniform over all plies that share the minimum strength ratio
  (same-orientation plies are exact ties under in-plane loads). The predicted
  critical ply is the arg-max logit.

AdamW (weight decay 1e-4), one-cycle learning-rate schedule, gradient
clipping, early stopping on the validation loss (best weights kept).

**Ensembles.** Each architecture is trained with 3 seeds; predictions are
averaged in standardised output space (logits are averaged too). Single-member
results are reported next to the ensembles to show the effect.

### Physics-informed hybrid surrogate

The trunk sees the layup and lamina properties but **not the load** (linear
elasticity: compliance is load-independent). It outputs a Cholesky factor `L`
with positive diagonal, giving a symmetric positive-definite dimensionless
compliance `a* = L Lᵀ = h E2 A⁻¹`. The rest is exact and differentiable:

```
ε⁰ = a* N / (h E2)                       mid-plane strain (κ = 0)
ε₁₂ = T(θ) ε⁰  (double-angle form)       ply strains, material axes
σ₁₂ = Q ε₁₂                              ply stresses
R_k, FI_k = Tsai-Wu (stable root form)   strength ratios, failure indices
SF = min R_k, FPF = SF |N|, critical ply = argmin R_k
Ex = E2 / a*11, A = h E2 (a*)⁻¹, displacement from ε⁰
```

Bending stiffness (D11, D22, D66) comes from a data head, and the LPF load
is predicted as `FPF · exp(softplus(·))` so that `LPF ≥ FPF` always holds. Every
target goes through the same standardised loss as the other models.

This is a *hybrid* surrogate. The lamina constitutive law and the Tsai-Wu
formula are re-implemented in PyTorch inside the model, but the model never
calls the numerical solver; what is learned is the laminate homogenisation
(compliance). A unit test injects the true compliance and checks that the model
reproduces the solver's ply stresses, strength ratios, safety factor and
stiffness to 1e-6. Assumptions: symmetric laminates under in-plane loads
(κ = 0) and Tsai-Wu as the governing criterion, as in the dataset. Extending it
to unsymmetric laminates or bending would mean predicting the full 6×6
compliance.

Baselines (scikit-learn, same flattened inputs, scalar targets): Linear
Regression, Random Forest (200 trees), Gradient Boosting (histogram GBM, one per target).

## 5. Evaluation

On the test split: R², MAE, RMSE in physical units; R² in transformed space
(log / asinh, the scale on which relative accuracy matters); median and 95th
percentile relative error; error histograms. Critical-ply quality is reported
as exact accuracy (ties between same-orientation plies count as correct),
accuracy within 2 % and 5 % of the true minimum strength ratio (orientations
closer than the ±3 % material scatter are physically indistinguishable), and
the strength-ratio overestimate on the wrong picks;
breakdown by material, ply count and load type. Example laminates are compared
ply-by-ply against CLT. Timing compares the CLT solver (with and without
progressive analysis) with batched and single-design surrogate inference on CPU.

## 6. Optimisation (`laminate_surrogate/optimization.py`)

NSGA-II (fast non-dominated sorting, crowding distance, binary tournament,
one-point crossover on the angle string, angle reset / ply-count / ply-swap
mutation, duplicate removal) with Deb's constrained domination. Objectives:
areal mass (exact), −stiffness, −FPF load, max failure index (surrogate).
Constraints: displacement, safety factor (both with a 5 % surrogate margin),
thickness, ply count and angle set (encoding), and a **validity constraint**
that keeps `|N|/h` inside the training range so the surrogate is never used to
extrapolate. Every Pareto design is re-analysed with CLT; the reported
feasibility is the CLT feasibility. A reference NSGA-II run driven directly by
CLT is provided for comparison.

## 7. Limitations

* CLT assumes thin plates, perfect bonding, linear elasticity, no
  interlaminar (free-edge) stresses, no buckling, no hygrothermal residual stress.
* The ply-discount LPF model is a simple engineering estimate; it is not a
  damage-mechanics model.
* Material values are representative textbook data, not design allowables.
* The surrogate is only valid inside the sampled design space (materials, Vf,
  4–24 symmetric plies, 15° angle grid, |N|/h = 20–800 MPa, in-plane loads).
  Even inside it, coverage is uneven: random stacking sequences rarely produce
  strongly coupled unbalanced layups (many plies at the same +θ). Surrogate errors
  of 25–35 % were observed there, and an optimiser seeks such extremes. CLT
  verification of optimised designs is therefore mandatory; the optional
  balanced-laminate constraint (A16 = A26 = 0, exact from Σ t sin2θ and Σ t sin4θ)
  keeps the search in the well-covered region.
* CLT itself is cheap (≈ 1–5 ms per load case here). The speed-up therefore
  comes mainly from batched inference; the surrogate framework becomes most
  valuable when the ground-truth solver is expensive (e.g. FE, progressive
  damage, buckling), and the same pipeline applies unchanged to such data.
