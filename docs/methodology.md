# Methodology

This document describes the physics, the data-generation protocol, the learning
set-up and the validation procedure. Equations use the notation of Jones,
*Mechanics of Composite Materials*, and Daniel & Ishai, *Engineering Mechanics of
Composite Materials*. Units: MPa, mm, N/mm, N·mm, K.

## 1. Classical Laminate Theory (`laminate_surrogate/clt.py`)

**Lamina.** Plane-stress, orthotropic, linear elastic. On-axis reduced stiffness

```
Q11 = E1/(1-ν12ν21)   Q22 = E2/(1-ν12ν21)   Q12 = ν12E2/(1-ν12ν21)   Q66 = G12
```

**Rotation.** `Q̄(θ)` follows from the standard fourth-order transformation
(`m = cos θ`, `n = sin θ`). Strains are engineering strains; global→local
strain and local→global stress rotations are implemented separately and tested
against each other (`σ_xy = Q̄ ε_xy`).

**Laminate.** Ply `k` occupies `z_{k-1} ≤ z ≤ z_k`, ply 0 at the bottom.

```
A = Σ Q̄_k (z_k − z_{k−1})      B = ½ Σ Q̄_k (z_k² − z_{k−1}²)      D = ⅓ Σ Q̄_k (z_k³ − z_{k−1}³)
[N + N_th; M + M_th] = [[A, B], [B, D]] [ε⁰; κ]
```

The full 6×6 system is solved, so manufactured specimens with `B ≠ 0`
(misaligned / uneven plies) develop curvature under in-plane load. Ply
strains `ε(z) = ε⁰ + zκ` are evaluated at the bottom and top of every ply.
Effective constants use the blocks of the **full inverse**
`[[a, b], [bᵀ, d]] = ABD⁻¹` (`Ex = 1/(h a11)`, flexural `Exf = 12/(h³ d11)`),
which is correct for `B ≠ 0`; for symmetric laminates it reduces to `A⁻¹`, `D⁻¹`.

**Hygrothermal residual stresses and service environment.** Every row has a
service environment (temperature `T` and equilibrium moisture content `M`,
nominal design inputs). The free ply strains relative to the stress-free state
are

```
e_i = α_i (T − T_sf) + β_i M/100            (i = 1, 2;  T_sf = cure temperature)
N_r = Σ Q̄_k e_xy,k (z_k − z_{k−1})      M_r = ½ Σ Q̄_k e_xy,k (z_k² − z_{k−1}²)
σ_k = Q̄_k (ε⁰ + zκ − e_xy,k)
```

Cooling from cure puts the matrix into transverse tension; absorbed moisture
swells it and relieves (or reverses) the residual stress. Matrix-dominated
properties (E2, G12, Yt, Yc, S) follow Chamis' hygrothermal law (NASA
TM-83320): `Tg,wet = (0.005 M² − 0.10 M + 1) Tg,dry`,
`P/P0 = √((Tg,wet − T)/(Tg,dry − T0))` (°F, T0 = 70 °F), clipped to
[0.2, 1.25]; it is exactly 1 at the reference condition (21 °C, dry).
`β1 = 0`, `β2 = 0.6` (Kaw, Tab. 2.1, carbon and glass/epoxy; swelling per unit
moisture is only weakly material dependent, Sandia study on Kevlar 49 /
S2-glass / AS-3501, so the same values are used for Kevlar/epoxy).

| material | T_sf (cure) | Tg,dry | M_max |
|---|---|---|---|
| T300/5208, AS4/3501-6 | 177 °C | 210 / 200 °C | 1.5 / 1.6 % |
| IM7/8552 | 180 °C | 200 °C | 1.1 % |
| E-glass/epoxy, Kevlar49/epoxy | 120 °C | 130 °C | 1.2 / 3.5 % |

These replace the former *effective* ΔT values (−120 K carbon, −80 K glass,
−70 K Kevlar), which were tuned so that linear-elastic residual stresses
would not crack Kevlar cross-plies in cure. With the physical ΔT a ply whose
matrix fails under the residual stress alone (e.g. a cold, dry Kevlar
cross-ply) is **transversely cracked before loading**. First-ply failure has
then already happened at zero mechanical load, so the FPF load, the material
safety factor and the structural safety factor are 0 and the specimen is
rejected from the datasets (1.5 % of all rows, 5.9 % of the Kevlar rows,
≤ 0.9 % for the carbon systems, none for E-glass). The cracked plies are still
discounted (E2, G12, ν12 × 10⁻³, residual field recomputed until no further
ply cracks) for the stiffness, LPF and buckling outputs.
*Why not count only further fibre failures?* An earlier version did, and a
fully cracked Kevlar laminate at 21 °C dry then had a material SF of 3.9
while the same laminate with 1 % moisture (intact) had 1.1: colder or drier
conditions looked several times safer. Defining FPF as the first matrix or
fibre failure, including cracking in cure, removes this discontinuity. The
dataset samples `T ∈ U(−55, 70) °C` and `M ∈ U(0, M_max)`.

The residual and mechanical solutions are superposed; residual stresses are
self-equilibrated (tested: `Σ σ_res t = 0`; a single-orientation laminate has
none; moisture reduces the residual stress of a cross-ply).

**Verification** (`tests/test_clt.py`, `tests/test_physics.py`): isotropic plate,
rotation invariants, in-plane isotropy of `[0/±45/90]s`, `B` of symmetric /
cross-ply laminates, force equilibrium, pure bending, `Ex = Nx/(h εx)` for an
unsymmetric free plate, residual-stress equilibrium and signs.

## 2. Failure criteria (`laminate_surrogate/failure.py`)

| criterion | failure index `FI` (fail when ≥ 1) |
|---|---|
| Maximum stress | `max(σ1/X, σ2/Y, |τ12|/S)` (X, Y sign dependent) |
| Maximum strain | `max(ε1/ε1u, ε2/ε2u, |γ12|/γ12u)`, `εu = strength/modulus` |
| Tsai-Hill | `(σ1/X)² − σ1σ2/X² + (σ2/Y)² + (τ12/S)²` |
| Tsai-Wu | `F1σ1 + F2σ2 + F11σ1² + F22σ2² + F66τ12² + 2F12σ1σ2`, `F12 = −½√(F11F22)` |
| **Hashin (default)** | fibre tension `(σ1/Xt)² + (τ12/S)²`, fibre compression `(σ1/Xc)²`, matrix tension `(σ2/Yt)² + (τ12/S)²`, matrix compression `(σ2/2S_T)² + [(Yc/2S_T)² − 1] σ2/Yc + (τ12/S)²` |

`S_T = Yc / (2 tan 53°)` (Puck / LaRC03 fracture-plane estimate). Hashin is
mode-separated, so the failure mode (fibre / matrix) follows from the active
mode (a pure-shear tie is classified as matrix).

**Strength ratio with residual stress.** Only the mechanical load is scaled:
`R` is the smallest `λ ≥ 0` with `FI(σ_res + λ σ_mech) = 1`, found by a
logarithmic scan followed by bisection (closed forms are used when there is no
residual stress; both agree to 1e-12). `R = 0` if the residual stress alone
violates the criterion ("cure-cracked", see §1: FPF = 0, specimen excluded).

**First-ply failure.** `SF_mat = min_k R_k`, `FPF load = SF_mat · |N|`,
critical ply `= argmin_k R_k`. Because the residual stress does not scale,
the FPF *load* depends only on the load direction (invariant under N → cN).

**Progressive failure / last-ply failure.** Ply-discount method under
proportional mechanical loading, residual stresses recomputed after every
degradation:

1. Solve; compute `R_k` for intact plies (governing criterion) and the
   fibre-only ratio for matrix-cracked plies.
2. Candidate load factor `λ' = max(λ, min R)`. **Before accepting it**, the
   total mid-plane strain `|ε_th + λ' ε_mech|` is checked: if it would exceed
   5 %, the laminate fails by excessive deformation at the factor where 5 % is
   reached and the analysis stops. No accepted state ever exceeds the limit.
3. Degrade the failing plies (matrix: `E2, G12, ν12 × 10⁻³`; fibre: all
   moduli `× 10⁻³`) and repeat until all plies have failed in the fibre mode.

## 3. Plate buckling (`laminate_surrogate/buckling.py`)

Simply supported `a × b` plate (default 200 × 200 mm, configurable),
Rayleigh–Ritz with `w = Σ W_mn sin(mπx/a) sin(nπy/b)`, 7 × 7 terms, Gauss–Legendre
quadrature. The strain energy uses the full `D` matrix including `D16`, `D26`
(bend–twist coupling, so the sign of the shear load matters); for unsymmetric
specimens `D* = D − B A⁻¹ B`. The critical factor of the in-plane load is
`λ_cr = 1 / max μ` with `−G(N) W = μ K W`; a load with no compressive
component cannot buckle the plate (`max μ ≤ 0`). The solver stores a sentinel
10⁶ N/mm for such rows, but the sentinel is **never learned or scored as a
value**: the models learn the inverse buckling load `1/N_cr ≥ 0`, which is
exactly 0 for these rows (see §5), and the buckling-load metrics are computed
only on rows that can buckle. Verified: isotropic square plate,
uniaxial `N_cr = 4π²D/b²` (exact), specially orthotropic Navier solution
(exact), shear coefficient 9.33 (literature 9.34).

**Post-buckling capacity.** A buckled plate keeps carrying load through its
supported edges (effective width, von Kármán / Marguerre). The ultimate load
factor is estimated as `λ_pb = √(λ_cr · λ_mat)` for `λ_cr < λ_mat` (the edge
strip reaches the material failure load while the buckled centre carries
only the buckling stress), `λ_mat` otherwise.

**Free-edge delamination** (`analysis.free_edge_delamination`). Near a
traction-free edge the ply-stress mismatch of every sublaminate must be
transferred through the interface below it. A free edge exists parallel to a
principal direction of `N`, so each principal load is checked on its own as
a uniaxial load (this recovers the straight-edge coupon). For the sublaminate
above an interface, equilibrium of the edge boundary layer gives the shear
forces `F_n = Σ σ_nn,k t_k`, `F_t = Σ σ_nt,k t_k` and the peeling moment
`M_z = Σ σ_nn,k t_k (z̄_k − z_i)`. With an exponential boundary layer of decay
length `λ = κ h` and the Kim & Soni average over one ply thickness `b0`:

```
τ = F (1 − e^{−b0/λ}) / b0        σ_z = M_z e^{−b0/λ} / λ²
(⟨σ_z⟩/Zt)² + (τ_nz/S13)² + (τ_tz/S13)² = 1     (Zt = Yt, S13 = S12)
```

residual (constant) + mechanical (scaled) parts, smallest positive root over
all interfaces and both principal edges. `κ = 0.5` was calibrated on one
experiment (O'Brien laminate A, below) and validated on two others.

**Structural safety factor** `SF = min(SF_mat, λ_cr, λ_delam)` (buckling not
allowed below ultimate load) and **collapse safety factor**
`SF_collapse = min(λ_pb, λ_delam)` (buckling allowed), with the governing mode
(material / buckling / delamination) reported. The 200 mm panel represents a
stiffener bay; a 500 × 500 mm unstiffened panel would be buckling-critical in
nearly every compressive case.

**Validation against experiments** (`scripts/validate_experiments.py`,
`data/experimental/benchmarks.json`, solver only):

| experiment | quantity | test | solver | error |
|---|---|---|---|---|
| O'Brien (NASA TM-84592) [±45/0/90]s T300/5208 | delamination onset strain, interface | 0.0057, 0/90 | 0.0058, 0/90 | +2 % (calibration) |
| O'Brien [45/0/−45/90]s | onset strain, interface | 0.0065, −45/90 | 0.0062, −45/90 | −5 % |
| O'Brien [0/±45/90]s | onset strain, interface | 0.0073, −45/90 | 0.0066, −45/90 | −10 % |
| Rail shear T300/976 [0₆/90₆]s (Sleight et al.) | final failure Nxy | 117.0 N/mm | 95.0 N/mm | −19 % |
| Starnes & Rouse C4, T300/5208, compression | buckling load | ≈ 259 N/mm (from figure) | 240 N/mm | −7 % |
| Starnes & Rouse C4 | collapse load | 568.4 N/mm | 653.7 N/mm | +15 % |

The delamination model finds the observed interface and the observed order
of the three laminates. The rail-shear strength is underpredicted because the
linear-elastic analysis has no shear non-linearity or in-situ strength
increase and includes the residual stress. The collapse estimate is 15 %
unconservative; the test panel failed by transverse shear at the buckle node
line, which the effective-width model does not represent (a nonlinear FE
analysis with Hashin's criterion is +7 %). The surrogate is compared where its
inputs are inside the training space (O'Brien, rail shear); panel C4 has a
different plate size than the training data.

## 4. Dataset: nominal design vs. manufactured specimen (`dataset.py`, `materials.py`)

**Nominal design (model inputs).**

| quantity | sampling |
|---|---|
| material | uniform over 5 systems (T300/5208, AS4/3501-6, IM7/8552, E-glass/epoxy, Kevlar49/epoxy) |
| target fibre volume fraction | uniform in a constituent-specific range |
| nominal lamina properties | database values × micromechanics ratio (ROM / Halpin–Tsai; density also by ratio, so the nominal Vf reproduces the database exactly) |
| ply thickness | uniform 0.10–0.30 mm |
| stacking | symmetric, 4–24 plies, angles {0, ±15, ±30, ±45, ±60, ±75, 90}; 50 % balanced (+ coupled-layup sampler for adaptive sampling) |
| load | uniaxial x / y, pure shear, biaxial or general; `|N|/h` log-uniform 20–800 MPa |

**Manufactured specimen (hidden, never an input).** Every row is a separate
specimen, drawn reproducibly from `(seed, configuration, load case)`:

| tolerance (1σ) | value |
|---|---|
| ply misalignment | 1.2° per ply → slight asymmetry, `B ≠ 0`, `A16/A26 ≠ 0` |
| ply thickness | CoV 2.5 % per ply |
| fibre volume fraction | CoV 2.5 % per specimen → moduli and fibre strengths via micromechanics |
| fibre strengths Xt, Xc | Weibull, CoV 4 %, one shared factor (Xc/Xt ratio kept, Xc ≤ Xt) |
| matrix strengths Yt, Yc, S | Weibull, CoV 7 %, independent |

The ground truth (CLT with `B`, residual stresses, Hashin, progressive failure,
buckling) is computed for the specimen; the specimen values are stored in
`act_*` columns for traceability only. With these tolerances the specimen
safety factor differs from the nominal one by a median of 6 % (p95 29 %),
stiffness by ~2 %: this is **irreducible (aleatoric) scatter**, so a surrogate
that sees only nominal inputs cannot reach R² = 1. `uncertainty: false` gives
the idealised, noise-free data.

**Leakage control.** Splits (70/15/15 %) are made on the nominal
stacking-sequence signature, so the test set contains only unseen stacking
sequences. A separate **stress test** (coupled layups and optimiser-found
designs, all layups absent from the training data) measures robustness.

**Adaptive sampling** (`adaptive.py`, `scripts/adaptive_sampling.py`).
Run with the *same* ground truth as the final models (Hashin, residual
stresses, buckling, hidden variability): a physics-informed ensemble is first
trained on the random designs only (round 0). In each round, 30 random design
problems are optimised with the current surrogate; the designs the optimiser
reaches plus 4,000 strongly coupled layups are labelled with the solver, and
the worst-predicted 70 % (+ 30 % random) of 6,000 rows are added
(error score: log errors of SF, structural SF, FPF, LPF, displacement, A11,
fi_max and the transformed inverse buckling load); the ensemble is fine-tuned
and the next round searches with it (2 rounds). Test and stress-test designs
are excluded from the candidates; new designs go 85/15 % to train/validation.
**Targeted sampling** (`scripts/targeted_sampling.py`). General adaptive
sampling cannot cover the narrow region one particular optimisation explores.
For the thesis optimisation problem, the final NSGA-II populations of the
best surrogate on the problem and on 11 neighbouring problems (load scaled
0.7–1.3 and perturbed, SF requirement 1.2–2.0), plus 3,000 random layups of
the problem's design space under design-like loads, are labelled with the
solver at the problem's environment (21 °C, dry); 3,000 rows (70 %
worst-predicted, 30 % random) are added and every ensemble is fine-tuned
(30 epochs, lr 5·10⁻⁴, same preprocessor). Test and stress-test layups are
excluded. Cost: 4,920 solver labels, a fifth of the 24,160 evaluations of a
solver-driven NSGA-II run. After the cure-cracked rows were removed (§1) all
ensembles were fine-tuned for 20 more epochs. *Control:* the same starting
model fine-tuned for the same 50 epochs on v5 without the targeted rows has the
same test accuracy (structural SF R² 0.978) but finds no solver-feasible design
for the optimisation problem (0/160 in the final population vs. 105/160), so the
optimisation gain is due to the targeted rows, not to the extra training
(`results/optimization/targeted_sampling_study.csv`).

Data pipeline: `rebuild_thesis_data.py` (relabel the random design set, v5_base) →
`adaptive_sampling.py` (augmented set v5) → `train_and_evaluate.py` (trained on
v5) → `targeted_sampling.py` (v6, fine-tuning) → `train_and_evaluate.py
--eval-only` (evaluated with v6's unchanged test split).

## 5. Surrogate models (`laminate_surrogate/models.py`)

Inputs (nominal only): per-ply `cos2θ, sin2θ, cos4θ, sin4θ`, mask, `z/h`, `t/t_ref`;
scalars: log moduli and strengths (conditioned to the service environment),
ν12, Vf, ρ, t, n, log h, α1, α2, service temperature, moisture content, free
ply strains e1, e2, `N`, `N/h`, log|N|. Outputs: 17 scalar targets (incl. the
inverse buckling and delamination loads `q = 1/N_cr`, `1/N_delam`, transformed
as `log(1 + q · 100 N/mm)`; `q` is clipped at 0 when inverting), 4 per-ply
targets (σ1, σ2, τ12, log R) and a per-ply critical-ply logit. Derived:
`N_cr = 1/q` (∞ for `q = 0`), buckling and delamination factors, the
structural SF `min(SF, N_cr/|N|, N_delam/|N|)`, the post-buckling factor and
the collapse SF, all with the solver's formulas.

**Physical structure enforced by construction (all networks).**

| quantity | construction | property |
|---|---|---|
| Ex, Ey, Gxy, A, D | load-free trunk (layup + material only) | load-independent |
| FPF, LPF, 1/N_cr, 1/N_delam | layup + load **direction** `N/|N|` only | invariant under N → cN |
| safety factor | `FPF / |N|` | exact identity |
| max strain, displacement | `|N| · f(layup, direction)` | exactly linear in N |
| LPF | `FPF · exp(softplus(·))` | `LPF ≥ FPF` always |
| fi_max | `SF^(−k)`, `k = exp(g) ∈ [0.05, 20]` learned | `fi_max > 1 ⇔ SF < 1` (never "failed but safe") |
| ply stresses | full load input | affine in |N| (residual stresses) |

| model | idea |
|---|---|
| MLP | 512-512-512-256 trunk + direction / magnitude heads |
| ResMLP | residual blocks (width 384) |
| 1D CNN | dilated residual convolutions along the stack, masked mean/max pooling fed back to every ply |
| Physics-informed hybrid | approximate closed-form physics + learned corrections (below) |

**Physics-informed hybrid.** Learned, load-free: the in-plane compliance
`a* = h E2 A⁻¹ = L Lᵀ` (Cholesky), a per-ply residual stress
`σ_res,k = E2|e2 − e1| · g(ply_k, laminate)` that depends on `|z|`
(mid-plane symmetric by construction) and is projected onto self-equilibrated
fields (rotated to laminate axes, thickness-weighted mean removed, rotated
back), so `Σ σ_res,k t_k = 0` and, by symmetry, `Σ σ_res,k z_k t_k = 0` hold
exactly, as for real cure stresses without external load; and the bending
stiffness. Closed form:
`ε⁰ = a* N/(h E2)`, ply strains and stresses, the **Tsai-Wu** strength ratio
with residual stress (quadratic root). The ground truth uses Hashin, the
specimen's `B ≠ 0` and hidden scatter, so the physics is only *approximate*:
a learned, bounded correction `log R_k = log R_TW,k + δ_k(ply, laminate,
direction)` closes the gap; `fi_max` (a Hashin index, tied to the SF as in
the table above) and the inverse buckling and delamination loads come from data heads. The model therefore does not replicate the data
generator (no circularity). A unit test checks that, for idealised data
(no scatter, no residual stress, Tsai-Wu) and the true compliance, the
zero-initialised model reproduces the solver exactly.

**Training.** `L = MSE(scalar) + 0.5 · weighted masked MSE(ply) + 0.1 · CE(critical ply)`;
plies near the weakest one weigh up to 5×; AdamW, one-cycle schedule, early
stopping; 3-seed ensembles. Baselines (scikit-learn, same inputs): Linear
Regression, Random Forest, histogram Gradient Boosting.

## 6. Evaluation

**Primary metrics are in physical units**: R², RMSE, MAE, median and 95th
percentile relative error (transformed-space R² is reported as secondary).
Critical ply: exact accuracy (same-orientation ties count as correct) and
accuracy within 2 % / 5 % of the true minimum strength ratio.

**Physical-consistency metrics** (`physics_consistency_metrics.csv`, test set):

| metric | definition |
|---|---|
| `lpf_lt_fpf_rate` | % predictions with LPF < FPF |
| `voigt_violation_rate` | % predictions with Ex > A11/h or Ey > A22/h or Gxy > A66/h |
| `sf_fpf_inconsistency_pct` | median `|FPF − SF·|N|| / FPF` |
| `equilibrium_error_pct` | median `‖Σ σ_xy,k t_k − N‖ / ‖N‖` of predicted ply stresses (nominal angles / thicknesses) |
| `load_scaling_drift_*_pct` | median `|y(2N)/y(N) − 1|` for A11, D11, FPF and LPF load |
| `z_symmetry_error_MPa` | median mean `|σ_k − σ_(n−1−k)|` over symmetric ply pairs |
| `fi_sf_inconsistency_rate` | % predictions with SF < 1 but fi_max < 1, or SF > 1 but fi_max > 1 |
| `residual_force_MPa` | median `‖Σ σ_res,k t_k‖ / h` of the learned cure residual stresses (hybrid only) |

What "by construction" covers: the zero-violation entries of the hybrid model
are the properties listed in the tables above. The equilibrium of the *total*
predicted ply stresses with the applied load is **not** exact (it holds in
closed form for the learned compliance, but the learned compliance only
approximates the specimen data), so `equilibrium_error_pct` is reported as an
error, not as a guarantee.

The ground truth itself is listed as a reference row: hidden misalignment and
thickness variation make real specimens slightly unsymmetric and change the
equilibrium with nominal thicknesses, so its ply-level values are not zero.

## 7. Optimisation (`laminate_surrogate/optimization.py`)

NSGA-II with Deb's constrained domination. Objectives: areal mass (exact),
−stiffness, −FPF load, max failure index (surrogate). Constraints:
displacement and **structural** safety factor (material, buckling and
free-edge delamination) with a 5 %
surrogate margin, thickness, ply count, angle set, optional balance
(`A16 = A26 = 0`, exact), an exact cure-cracking constraint (residual-stress
analysis without load; cure-cracked designs are absent from the training data)
and a validity constraint keeping `|N|/h` inside the training range. Every Pareto design and the whole final population are
re-analysed with the solver (nominal design); the reported feasibility is the
solver feasibility.

*Uncertainty penalty (optional, off).* `uncertainty_z > 0` replaces the
surrogate SF and displacement by `SF·e^(−z s)` and `d·e^(+z s)`, where
`s = √(s_ens² + s₀²)`, `s_ens` is the standard deviation of the log
predictions of the ensemble members and `s₀` a floor; `auto` sets `s₀` to the
median spread and `z` to the 90 % quantile of `(log ŷ − log y)/s` on the
stress test. It was evaluated before targeted sampling and lowered the solver
feasibility (README, `uncertainty_penalty_study.csv`), because the ensemble members agree in the region the
optimiser selects while being wrong together.

## 8. Limitations

* Thin-plate CLT. Interlaminar stresses only through the closed-form
  free-edge estimate (one calibrated parameter, validated on three coupons);
  no delamination growth, impact or notch effects. Linear (Ritz) buckling of
  a simply supported panel; post-buckling capacity from an effective-width
  formula, not a geometrically non-linear analysis (+15 % vs. one test).
* Linear-elastic hygrothermal residual stresses (stress-free temperature =
  cure temperature, equilibrium moisture, no viscoelastic relaxation);
  Chamis' empirical degradation law; representative T_sf, Tg and M_max.
* No in-situ strength increase of embedded plies and no shear non-linearity
  (rail-shear failure −19 % vs. test).
* The ply-discount LPF model is an engineering estimate, not damage mechanics.
* Material and thermal data are representative textbook values; tolerance
  levels are typical, not measured for a specific process.
* The surrogate is valid only inside the sampled design space and is trained
  on nominal inputs, so it predicts the expected behaviour of a manufactured
  specimen; its error includes the irreducible specimen scatter.
* The analytical solver is cheap (≈ 25 ms per case including progressive
  failure, residual stresses and buckling); speed-ups come from batched
  inference and grow with the cost of the ground-truth model.
* The solver is verified against closed-form solutions (unit tests: CLT,
  Navier and isotropic buckling, Hashin) and six published experiments, not
  against an independent finite-element model.
