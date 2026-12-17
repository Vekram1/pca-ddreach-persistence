# Proposed conservatism extensions and comparison protocol

**November 24 completion:** the [final experiment suite](final-research-results.md)
now includes fresh independent calibration/testing, five calibration repetitions,
the covariance-scale control, fixed-direction verification tasks and 120 synthetic
cases. The primary PCA ellipsoid's width reduction is 16.46% in the prespecified
primary run. Remaining work is presentation and writing; the proposal below
records the earlier design and additional future candidates.

Proposed November 12, 2026. At proposal time, these changes had not been implemented
or shown to improve the frozen 2025 reconstruction. The current result is the
[completed hovering experiment](hover-experiment1-results.md); mathematical
validity and close prior art are reviewed in
[the related-work audit](conservatism-related-work-audit.md).

Same-day follow-up: [the shape-only ellipsoid pilot](ellipsoid-pilot-results.md) now has positive development results, including an 18.24% primary width reduction. Fresh final validation is pending; the other candidates remain unimplemented. The protocol below records the original proposal.

November 13 follow-up: the [four-way geometry ablation](geometry-ablation-results.md)
now separates orientation from shape. The state-axis box has the narrowest
coordinate bands, while the PCA ellipsoid has the smallest 12D error volume.
Among ellipsoids, PCA improves mean paired coordinate width by 9.25% and median
error volume by about 162.5 times. The ablation supports retaining PCA for joint
geometry, but does not establish universal superiority or replace fresh final
validation. Candidates B and C remain unimplemented.

## What is already established

The reconstructed 2025 method has a median coordinate-width ratio 0.5506 versus
the reconstructed 2024 method. Its calibrated per-time 12D error volume is smaller
at all 100 times. That is a reproduction of the PCA method's benefit, not evidence
of a new extension improving the 2025 method.

Replacing the local NNV approximate-star output bounds with global exact ReLU
optimization reduced median final coordinate width by about 6.3%. This improves
the earlier approximate implementation. The 2025 hovering experiment already uses
exact-star, so exact output optimization is not by itself a new algorithmic
improvement over that paper. [PCA-DDReach Table 1](https://arxiv.org/html/2505.14935v1#S4).

Current integrated 2025/2024 width ratios are x=1.0417, y=1.0595, u=1.1353 and
v=1.1218, despite the much smaller high-dimensional error volume. This motivates
targeting final supports and widths, rather than reporting volume reduction alone.
The comparisons use different surrogate families and an author baseline checkpoint;
the geometry-only extension comparison must hold the 2025 predictors fixed.

## Candidate A: a calibrated ellipsoid instead of a PCA box

Priority: first experiment. This can reuse the frozen predictors and the exact
surrogate coordinate extrema, isolating the effect of error-set shape.

Keep each step's fitted center `mu_q`, basis `V_q` and positive scales `s_q`
unchanged initially. With residual `e_q`, normalized principal error is
`z_q = diag(s_q)^(-1) V_q^T (e_q-mu_q)`.

- Frozen 2025 box score: `S_inf = max_q ||z_q||_inf`.
- Proposed ellipsoid score: `S_2 = max_q ||z_q||_2`.

Independently conformalize each fixed score using the same coverage target and
finite-sample rank. The candidate error region at time q becomes
`mu_q + V_q diag(s_q) {z: ||z||_2 <= rho_2}`. It limits the combined size of
principal errors, avoiding some corners of a box where all components attain their
extremes simultaneously. This is a hypothesis about tighter calibrated geometry,
not a guarantee of improvement.

For any physical direction a, the support half-width is available analytically:

```
box:        rho_inf * ||diag(s_q) V_q^T a||_1
ellipsoid:  rho_2   * ||diag(s_q) V_q^T a||_2
```

The two calibrated radii differ. Comparing the two norms at the same arbitrary
radius would be misleading. A larger calibrated ellipsoid radius can erase the
gain, and some physical directions can become wider.

For dimension d=12, the ellipsoid volume is
`pi^(d/2)/Gamma(d/2+1) * rho_2^d * product_j(s_qj)`, because V is orthogonal.
The corresponding box volume is `2^d * rho_inf^d * product_j(s_qj)`.
Compare these only after calibration. These are error volumes, not volumes of the
inflated neural reachable sets.

Coordinate envelopes add analytic error supports to the fixed surrogate supports.
Exact joint membership of a nonlinear image plus an ellipsoid can need conic
mixed-integer optimization. An outer polytope can be used for sound propagation,
but its approximation cost and looseness must be counted. Until joint membership
is resolved, report the sufficient whole-trajectory error event and projection
containment separately; do not compare new projection coverage against old joint
membership coverage as if they were the same measure.

After the shape-only ablation, covariance scales or learned positive relative
scales are possible follow-ups. Keep those changes separate from replacing the
norm so their effects can be identified. Convex conformal shape design already
has prior art, including [Tumu et al. (2024)](https://proceedings.mlr.press/v242/tumu24a.html),
which PCA-DDReach cites. This proposal is a benchmark extension, not a claim to
have invented conformal ellipsoids.

## Candidate B: initial-state-localized error geometry

Priority: second experiment, especially if training/development diagnostics show
that residual bias or spread varies materially with initial state.

Use a small fixed partition of the six varying initial coordinates. Select its
size and boundaries using training/development data only; begin with a small
candidate grid such as 1, 4 and 8 cells rather than 64 poorly supported cells.
Fit a residual center and positive shape in each cell at each recorded time.
Keep one deterministic cell label `c=g(x0)` for the entire trajectory.

Calibrate a single pooled score, for example

```
S_i = max_q ||diag(s_cq)^(-1) V_cq^T (e_iq-mu_cq)||_inf,
c = g(x0_i).
```

There is still one scalar per complete trajectory and one quantile of all 20,000
calibration scores. Conditional on the independent fitted geometry, this is a
fixed score of the sampled `(initial state, trajectory)` pair. The exchangeable
rank argument therefore gives marginal whole-trajectory coverage in the no-shift
setting. Input-dependent normalized split conformal scoring is established prior
art; see [Lei et al., Section 5.2](https://arxiv.org/html/1604.04173v2#S5.SS2).

It does not prove 99.99% coverage within every cell or at every initial state.
Separate cell-wise 99.99% calibration is unsuitable here: 20,000 trajectories
divided into 64 cells gives roughly 312 examples per cell, far below the required
finite-threshold sample count.

The paired local outer flowpipe is

```
union_c product_q [ Reach(F_q, I_c) + Error_qc ].
```

Retain the same cell identity across times and match each local surrogate image
to its own error geometry. Taking a global union of errors and adding it to a
global surrogate union would reintroduce mismatched combinations. This proposal
also need not help: noisy cell estimates or a large pooled calibration score can
make it worse. With exact coordinate optimization, use a global-error control on
the same input partition to separate local-error gains from solver relaxation gains.

## Candidate C: preserve one shared initial state across time

Priority: stretch extension for joint/temporal properties, not a promise of
narrower Figure 3 bands. The paper's segmented surrogate construction uses a
block-diagonal product of individual stars. A common-input image
`{(F_1(x0),...,F_100(x0)): x0 in I}` excludes combinations obtained by choosing a
different input for each segment. [PCA-DDReach Section 3.1](https://arxiv.org/html/2505.14935v1#S3.SS1).

For example, if F1(x)=F2(x)=x, the product image is a square but the shared-input
image is a diagonal. Both exact one-time projections remain the same interval.
Evaluate this extension using cross-time supports such as
`max a^T(F_t2(x0)-F_t1(x0))`, temporal membership or fixed temporal safety tasks.
Start with pairs of times to measure feasibility before building a 100-network
joint optimization. Error variables remain independent unless a separately fitted
and calibrated temporal error model justifies coupling them.

## Experimental comparison and data separation

1. Freeze reconstructed 2024 and reconstructed 2025 as distinct baselines. Hold
   the 2025 networks, simulator, time grid, solver tolerances and nominal coverage
   fixed for all geometry-only variants. The 2024 comparison remains contextual
   because its training provenance and predictor architecture differ.
2. Treat the exposed 30,000-trajectory evaluation set as development data if its
   outcomes influence candidate design or selection. It cannot remain the final
   untouched test set for the extension.
3. Fit and select a small candidate set using training/development data only.
   Predeclare the primary variant and success measures. Do not increase the
   fitting-data budget only for the proposed method and attribute that gain solely
   to geometry.
4. Generate fresh final calibration data, preferably 20,000 trajectories. The same
   independent calibration trajectories can calibrate every predeclared fixed
   method, with a separate score/radius per method. Recalibrate the frozen baselines
   on that same pool for the paired comparison. Do not select a winner after
   inspecting final calibration sizes and still claim ordinary split-conformal
   validity for that adaptive selection.
5. Generate at least 30,000 fresh final evaluation trajectories after freezing the
   complete methods. Evaluate all methods on the same trajectories. Keep one
   maximum score/inclusion result per trajectory. Choose sample count in advance.
6. Repeat with independent calibration pools if time permits. Report run-to-run
   size changes; extreme 99.99% quantiles can be sensitive to the largest score.
   New training seeds are a separate robustness study, not needed to isolate the
   first fixed-surrogate geometry effect.

The current scope is no-shift hovering. A nonzero shift allowance for the old
score does not automatically apply to a new score; that needs a justified bound
for the new residual distribution or a stronger underlying distribution bound.

## Primary outcome and supporting metrics

Define a dimensionless primary width score against the recalibrated 2025 baseline:

```
J(M) = (1/12) sum_j
       integral_0^5 [U_M,j(t)-L_M,j(t)] dt
       / integral_0^5 [U_2025,j(t)-L_2025,j(t)] dt.
```

Baseline J=1; report `100*(1-J)` as average normalized integrated-width reduction.
This gives each state equal relative weight without adding meters and radians.
Also show every state's ratio so x/y or velocity regressions are visible. If a
position-focused objective is desired, declare those weights before final data
are accessed rather than selecting favorable states afterward.

| Measure | Purpose |
| --- | --- |
| Whole-trajectory error-region inclusion and exact binomial intervals | Check the sufficient coverage certificate at the common target |
| Joint flowpipe inclusion when resolved, plus projected inclusion separately | Avoid equating projected boxes with full membership |
| Primary J, median state/time width ratio, per-state and worst-case ratios | Measure useful tightening and expose tradeoffs |
| Calibrated error-region log volume | Measure joint residual geometry without claiming final-flowpipe volume |
| Fixed spatial and cross-time support widths or projected areas | Assess directional and temporal improvements |
| Fitting, calibration, reachability and membership time; peak memory | Measure the computation cost of tighter sets |

The objective is smaller sets at the same formal coverage target, with empirical
coverage uncertainty honestly reported. A smaller set obtained by lowering delta,
discarding test failures or ignoring unbounded residual directions is not a valid
improvement. With zero failures in 30,000 independent tests, the per-method
one-sided 95% failure upper bound is about 9.9853e-5. With failures, report the
appropriate larger bound rather than claiming a successful 99.99% empirical
certificate. Individual 95% intervals do not imply a simultaneous 95% statement
for all compared methods.

Widths are deterministic for a fixed fit and calibration. The 1,200 state/time
coordinates are correlated, not 1,200 independent experimental replications.
Use paired whole-trajectory resampling for test-dependent losses; use repeated
independent fitting/calibration runs to quantify variation of set-size metrics.
Empirical min/max envelopes are finite-sample diagnostics, not ground-truth
minimal 99.99% reachable regions. No such ground truth is available here.

## Changes that do not substantiate an improvement

- Uniformly shrinking every scale cancels after recalibration: rho grows by the
  inverse factor, leaving the final supports unchanged.
- Applying the 2024 analytic scale LP to all training residuals whose scales are
  already their coordinatewise maxima is a fixed point. For each coordinate its
  maximizing trajectory has normalized maximum one, forcing the same scale back.
- Dropping PCA components without separately bounding omitted errors loses the
  intended full-state guarantee.
- Reducing 12D error volume alone does not prove narrower physical projections or
  a smaller final reachable-set volume.
- Changing shared-input bookkeeping alone cannot narrow exact single-time bands.

## Recommended scope before November 24

Start with the shape-only calibrated ellipsoid comparison, using the same frozen
2025 predictors, centers, bases and scales. It changes one identifiable component
and reuses existing exact surrogate supports. Then test small-cell local geometry
if development evidence supports heterogeneity. Treat shared-input temporal
coupling as a separate extension if time remains. Preserve time for new final
calibration/testing, uncertainty analysis and the report; do not promise gains
before those comparisons run.

An appropriate eventual claim is: “At the same nominal whole-trajectory coverage,
our extension reduced the predeclared projected-width metric by X% relative to
our reconstructed 2025 baseline, with the following empirical coverage intervals
and runtime cost.” Novelty of the general geometry idea is a separate question.
