# Conservatism extensions: related work and validity audit

Checked November 12, 2026. Research only; no production changes. These are proposed
extensions to the frozen reconstructed 2025 baseline, not established improvements
or novelty claims. The completed comparison is recorded in
[hover-experiment1-results.md](hover-experiment1-results.md).

## Primary sources

1. [Hashemi et al., PCA-DDReach (2025), Sections 3.1–3.2](https://arxiv.org/html/2505.14935v1#S3): time-local full PCA geometry and training maxima; a single trajectory score; the global surrogate star uses block-diagonal segment generators. Section 3.2 itself cites earlier conformal coordinate/shape work.
2. [Hashemi et al., DDReach (2024), Section 4](https://arxiv.org/html/2407.11609v1#S4): a monolithic predictor, normalized trajectory maximum, and post-training optimization of coordinate scales. Equation (4.3) has an analytic scale update. Scale optimization is therefore already part of the comparison method.
3. [Lei et al., Distribution-Free Predictive Inference for Regression, Section 5.2](https://arxiv.org/html/1604.04173v2#S5.SS2), published in JASA (2018): fit location and positive local scale on proper training data, then pool normalized residuals for split conformal calibration. Local adaptivity does not require a separate calibration quantile for every input region.
4. [Tumu et al., Multi-Modal Conformal Prediction Regions by Optimizing Convex Shape Templates (2024)](https://proceedings.mlr.press/v242/tumu24a.html), [paper](https://proceedings.mlr.press/v242/tumu24a/tumu24a.pdf), Sections 3–4: fit convex shape templates on one dataset and conformalize on a separate dataset. Section 4 treats time-series predictions. This paper is already cited by PCA-DDReach.
5. [Barber et al., The Limits of Distribution-Free Conditional Predictive Inference (2021)](https://academic.oup.com/imaiai/article-abstract/10/2/455/5896927): distribution-free marginal coverage and coverage conditional on each input are materially different; unrestricted exact conditional coverage requires assumptions or uninformative sets.

## 1. Input-localized geometry with one pooled trajectory score

Concrete proposal, combining the principles above: select a deterministic cell
`g(x0)` using only initial state. Fit all cell boundaries, residual centers
`mu[g,q]`, full bases `V[g,q]`, and positive scales `omega[g,q,j]` on training or
development data. For each calibration trajectory compute exactly one scalar:

```
E_iq = observed_state_iq - F_q(x0_i)
R_i = max over q,j of
      abs((V[g(x0_i),q].T @ (E_iq-mu[g(x0_i),q]))[j]) / omega[g(x0_i),q,j]
```

Use a single quantile of all calibration trajectories, with the same finite-sample
rank convention as the frozen comparison. This score is a fixed function of the
entire sampled pair `(x0, trajectory)`, so the usual exchangeable-rank argument
applies conditional on the independent fitting data. This is an application of
adaptive normalized conformal scoring, not a claim of a new general theorem.

The guarantee is **marginal whole-trajectory coverage** under the specified input
distribution, not 99.99% coverage in each cell or for each initial state. A rare
cell can under-cover while the pooled target remains valid. Check subgroup
coverage diagnostically; do not promote it to a proved conditional guarantee.

This avoids splitting 20,000 calibration samples into 64 groups of roughly 312.
Those groups cannot support finite 99.99% thresholds individually. Under the
2025 paper's literal rank, roughly 20,000 samples would be needed per cell.
The pooled construction still has 20,000 scores. It does not manufacture
additional data or improve statistical resolution beyond that sample size.

For reachability, retain the pairing between an initial cell and its error shape:

```
X_local = union_g { tuples of [F_q(x)+e_q]_q :
                    x in I_g, e_q in mu[g,q] + rho*V[g,q]diag(omega[g,q])[-1,1]^12 }
```

A practical outer approximation may use per-segment cell reachsets, but retain
one cell identity across the trajectory. Adding the union of every cell's errors
to the union of all surrogate reachsets loses that pairing and can erase the
benefit. Piecewise-constant geometry is easier to bound soundly than continuous
learned shape functions; continuous shapes need verified joint image bounds.
Poorly fitted cells or an extreme global score can also make this proposal worse.

This proposal does not automatically protect against a changed initial-state
distribution. With shift, the required bound concerns the new fixed score's
distribution, or a stronger underlying joint-distribution bound that implies it.
Do not assume an empirical shift estimate for a previous score transfers unchanged.

## 2. Fit centers and shapes for the actual tightness objective

PCA diagonalizes sample covariance; it does not minimize a calibrated reachable
set's volume or projected widths. Training maxima can allocate scale according to
isolated samples rather than the intended objective. Candidate changes include
learned residual centers, relative axis scales, optimized rotations, ellipsoids,
or fixed-facet polytopes. All fitting and selection must precede final calibration.
These are established families of conformal shape design, especially in Tumu et al.

For the current box family, a physical direction `a` has error half-width
`rho * sum_j abs(a.T @ V_j) * omega_j`. A proposed directional loss should minimize
that quantity over declared state/task directions, including center effects when
optimizing final union supports. Minimizing a sum of widths and minimizing log
volume are different objectives. Fix units/weights before comparing candidates.
These directional objectives are implementation recommendations inferred from
the set support formula; the cited papers do not establish this particular
hover experiment's improvement in advance.

Uniformly shrinking every scale is ineffective: multiplying `omega` by `c>0`
divides every score and the calibrated radius by `c`, leaving `rho*omega`
unchanged. Improvement requires relative shape, location, dependence, or predictor
changes. Do not drop low-variance PCA directions without bounding their residuals.
Ordinary PCA rotation by itself also preserves volume.

Use a training/development quantile or width criterion to choose a shape, then
recalibrate the final fixed score. Selecting the smallest reported region among
many candidates after inspecting the final calibration scores is adaptive model
selection; ordinary split-conformal validity does not automatically survive.

## 3. Preserve one initial state across segment predictors

PCA-DDReach Section 3.1 explicitly constructs a global star from block-diagonal
segment stars. As represented, each segment may use a different feasible initial
state. A tighter surrogate trajectory set is the image of the **same** initial
state through all segment predictors. Preserve shared initial predicates, with
separate ReLU auxiliary predicates and all their constraints, or encode the
common input in a joint MILP. Error predicates must remain independently allocated
unless a separately calibrated temporal error model justifies coupling them.

Simple example: `F1(x)=x` and `F2(x)=x`, `x in [-1,1]`. The common-input image is a
diagonal line; the product of separate images is a square. Each time's exact
projection is still `[-1,1]`. More generally, preserving a shared initial state
cannot alter exact one-time projections if each per-time image and error set is
unchanged. It can improve joint membership, cross-time projections and temporal
properties. Merely changing variable bookkeeping cannot substantiate narrower
Figure 3 coordinate bands. With approximate propagation, changed relaxations may
affect bounds, but that is an additional backend effect to measure separately.

This follows from set projection and shared-variable semantics; it is not a
novelty finding. Joint assembly can be expensive, and a solver must retain every
constraint when unifying predicates. The old NNV Minkowski-sum shortcut that can
identify independent predicates must not be used to impose unproved dependence.

## Fair comparison and leakage controls

Freeze the reconstructed 2024 method and the original 2025 method as distinct
baselines. Compare each extension primarily against unchanged 2025, and also
report 2024 for context. Add localization, shape fitting and shared-input assembly
one at a time so their effects can be attributed.

The existing 30,000 evaluation trajectories are now exposed. If their errors,
exceptions or resulting metrics guide a fix, treat them as development data for
the extension and generate a fresh final test set. Fit/select candidates using
training/development data, freeze the choice, calibrate once on independent data,
then evaluate all frozen methods on the same fresh trajectories. The same
independent calibration set can calibrate several predeclared fixed methods, but
their individual marginal guarantees do not imply simultaneous coverage or cover
an adaptive choice made from those calibration results. Given prior inspection of
calibrated evaluation reports, a fresh final calibration pool is the clean option.

Report matched coverage target, solver tolerances, data budgets, runtime and
hardware. Use paired whole-trajectory error-region and actual flowpipe inclusion
indicators. Projection containment alone is insufficient. For uncertain membership,
retain solver status and directly checked witnesses instead of counting timeouts
as covered. Paired membership disagreements support a paired comparison; interval
or resampling calculations must use entire trajectories as the independent units.

For tightness report per-state integrated widths and fixed-direction support
ratios, selected spatial and cross-time projection areas, and residual-region
volume. Distinguish residual volume from final-flowpipe volume. Joint coupling
needs cross-time support/membership metrics because its one-time widths can be
unchanged. Geometry metrics for fixed fitted methods are deterministic; they do
not acquire uncertainty by pretending the 1,200 time/state coordinates are iid.
Use trajectory-level paired resampling for test-dependent losses, and repeated
independent fitting/calibration runs if claiming stability across runs.

The present source audit supports feasibility and identifies close prior art. It
does not establish that any proposed combination is new or better. A defensible
contribution can be a carefully tested extension and an explanation of when each
source of conservatism matters on this benchmark.
