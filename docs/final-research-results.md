# Final geometry experiments and presentation evidence

Completed November 24, 2026 for the December 1 project update. This study asks
when orientation, shape and scale estimation improve statistical reachability
on the reconstructed 12D hovering benchmark. It combines the completed 2024/2025
reconstruction with controlled geometry experiments and fresh final evaluation.

The primary PCA ellipsoid changes the normalized integrated-width score by
-16.46% relative to the separately
recalibrated PCA box in the prespecified primary pool. The corresponding median
12D error-volume ratio is 0.0102911. These quantify
coordinate bands and joint residual geometry separately; error volume is not
the volume of the final reachable set.

## Method

Each frozen ReLU predictor F_q maps the 12D initial state to one future 12D
state using a 24-neuron hidden layer. Initial states are uniform on [-0.2,0.2]
in their first six components, with the last six zero. The simulator records
100 future states at 0.05-second intervals over five seconds. Gaussian derivative
noise has standard deviations 0.05 in the first six components and 0.01 in the
last six; noise and controller updates are held at 0.05 seconds. ODE45 uses
relative/absolute tolerances 1e-6/1e-9. That update schedule is a documented
reconstruction assumption, not a recovered author timing specification.

For residual e_q = x_q - F_q(x_0), the normalized residual is
`z_q = diag(s_q)^(-1) V_q^T (e_q - mu_q)`. The box score is
`max_q ||z_q||_infinity`; the ellipsoid score is `max_q ||z_q||_2`.
There is one scalar per complete trajectory. Identity bases give the state-axis
controls; full PCA bases give the oriented variants. Means and all relative
scales are fixed from proper training data before calibration. Every variant
selects its own observed score at the paper's rank
`ceil(((L+1)^2/L) * delta)` in the zero-shift setting, without interpolation.

For direction a, box error support half-width is
`rho * ||diag(s_q) V_q^T a||_1`; ellipsoid half-width is
`rho * ||diag(s_q) V_q^T a||_2`. Add these supports and the projected mean to
the independently optimized neural surrogate supports. This produces sound
outer bounds in the declared directions under the calibrated error event,
without assuming that all coordinates or all segment predictions can share
arbitrary error correlations. The computation retains within-time neural-output
dependence; it does not construct the full common-input trajectory image.

## Scope and independent data

The protocol in [research_completion_v1.json](../configs/research_completion_v1.json)
was frozen before new simulation. All five methods share the 100 frozen
12-24-12 predictors, residual means, input domain and numerical tolerances.
PCA retains all 12 directions. State-axis and PCA maximum scales use the same
training-only maximum rule in their respective frames. The additional covariance
ellipsoid uses the square roots of the frozen training covariance eigenvalues;
all eigenvalues are positive and no direction is discarded.

Five independent calibration pools contain 20,000 trajectories each. A separate
test pool contains 30,000 trajectories, shared across all methods and pools.
All 130,000 new initial states are distinct and disjoint from the 92,000 old
training, calibration and development states. Seeds and simulator/checkpoint
hashes are retained. All calibration radii were saved before test scoring.

Primary coverage is 99.99%, shift allowance is zero, and the primary pool is
calibration_01. The literal paper rank is 20,000, the calibration maximum.
Secondary sweeps use 95% and 99% with their separately computed ranks. The
primary comparison was fixed as maximum-scaled PCA ellipsoid versus PCA box;
the additional comparisons do not replace that choice based on observed outcomes.
The reconstructed 2024 result remains contextual because it uses different
predictors and author-checkpoint training provenance.

## Fresh final results

Width and volume are normalized against the recalibrated PCA box = 1. Width is
the mean of 12 per-state integrated-width ratios over 0 to 5 seconds. Volume is
the median 12D error-region volume ratio over 100 future times. Miss counts use
30,000 whole trajectories, not independent state/time observations.

| Method | Width score | Median error volume | Error-region misses | Projection misses |
| --- | ---: | ---: | ---: | ---: |
| State-axis box | 0.7427 | 124.986 | 0 | 0 |
| State-axis ellipsoid | 0.9553 | 3.22044 | 2 | 0 |
| PCA box | 1.0000 | 1 | 1 | 0 |
| PCA max-scale ellipsoid | 0.8354 | 0.0102911 | 3 | 0 |
| PCA covariance ellipsoid | 0.8318 | 0.00872829 | 5 | 0 |


The primary ellipsoid's sufficient error-region certificate includes
29,997/30,000 test
trajectories (99.9900%). Its individual two-sided
95% binomial coverage interval is
[99.97078%,
99.99794%]. This test set
does not establish a 95%-confidence lower coverage bound of 99.99%. The nominal
calibration guarantee and finite-test uncertainty are separate statements.

![Final comparison](../output/research_completion_v1/figures/1_final_comparison.png)

The primary ellipsoid's state-width increases relative to PCA box are
w (+5.04%), yaw (+10.01%). The state-axis box has width
score 0.7427 and error-volume ratio
124.986. The covariance ellipsoid has width score
0.8318. These comparisons expose the tradeoff
between narrow physical intervals and compact correlated error geometry.

## Calibration stability and coverage sensitivity

| Method | Width score min / median / max across calibration pools |
| --- | --- |
| State-axis box | 0.6326 / 0.6915 / 0.7427 |
| State-axis ellipsoid | 0.8327 / 0.9354 / 0.9553 |
| PCA box | 1.0000 / 1.0000 / 1.0000 |
| PCA max-scale ellipsoid | 0.7430 / 0.8290 / 0.8360 |
| PCA covariance ellipsoid | 0.7423 / 0.8289 / 0.8328 |


For the primary PCA ellipsoid, the width score ranges from 0.7430
to 0.8360 across five independent calibration pools. These are
descriptive repeated-calibration results, not confidence intervals estimated
from 1,200 correlated state/time coordinates. The same 30,000 test trajectories
are reused for all pools; there are not five independent test sets. The complete
75 method/pool/coverage combinations and individual exact binomial coverage
intervals are in `final_results.csv` and `results.json`.

![Calibration stability](../output/research_completion_v1/figures/2_calibration_stability.png)

## Verification tasks

Twenty-six directions were fixed before fresh data: the 12 state axes, the six
pairwise sum/difference position directions, six body-velocity directions and
two roll/pitch directions. Coupled terms combine matching physical units.
For each direction and each future time, the surrogate support is computed
directly by globally optimizing the corresponding linear combination of neural
outputs. Coordinate-box approximations are not substituted for these supports.
The 14 additional directions require 2,800 new MILP optimizations; the 2,400
coordinate optimizations are reused.

The maximum new directional primal/dual solver gap is
3.19e-07; maximum direct network-witness
error is 7.57e-13. Supports use the
outward global dual bounds with numerical padding. These are numerical solver
certificates, rather than exact real-arithmetic proofs or zero-gap claims.

For a fixed direction a, the reported critical boundary is the smallest b such
that the constructed flowpipe certifies `|a^T x(t)| <= b` at all 100 recorded
future times. This is a threshold sweep for declared constraints, not a claim
that a newly invented mission specification was independently selected and met.
Each method uses its own calibrated error supports added to identical surrogate
supports. Smaller boundaries provide stronger certificates for that constraint.

| Method | Narrower directional integrated widths / 26 | Smaller required slab boundaries / 26 |
| --- | ---: | ---: |
| State-axis box | 24 | 24 |
| State-axis ellipsoid | 16 | 15 |
| PCA box | 0 | 0 |
| PCA max-scale ellipsoid | 24 | 23 |
| PCA covariance ellipsoid | 24 | 23 |


Compared directly with the state-axis box, the primary PCA ellipsoid needs a
smaller slab boundary in 14/26 directions, including
12/14 coupled directions. Thus the state-axis box's smaller mean
coordinate width does not make it the stronger verifier for every linear
constraint. Examples from the fixed direction list are x+y
(8.93% smaller boundary),
u+v (11.61%) and roll+pitch
(14.44%). These are
illustrative entries from the complete table, which also retains directions
where the ellipsoid regresses. The direction vectors are normalized as recorded
in the protocol, so the numerical boundary is for `(state_i +/- state_j)/sqrt(2)`.

![Coupled constraint benefit](../output/research_completion_v1/figures/8_coupled_constraints.png)

![Verification tasks](../output/research_completion_v1/figures/3_verification_tasks.png)

`verification_tasks.csv` retains all boundaries and directional width ratios,
including regressions. Empirical sampled extrema are diagnostic references,
not ground-truth minimal probabilistic reachable sets. Certification applies at
recorded times and the nominal whole-trajectory coverage target; no continuous
time or per-initial-state guarantee is established.

## Controlled geometry experiments

The synthetic study contains 120 cases: dimensions 2 and 12, covariance condition
numbers 1, 10 and 100, aligned and fixed rotated orientations, Gaussian and
multivariate Student-t errors with 5 degrees of freedom, and five repetitions.
Every fit uses 5,000 proper-training samples, 20,000 independent calibration
samples and 30,000 independent test samples. Paired orientations rotate the same
underlying samples. Every shape is separately calibrated at 99.99%.

These artificial residual cases isolate orientation, anisotropy and tail effects.
They are not a second dynamical-system reproduction. Their raw case summaries,
fit centers/bases/scales, seeds and test inclusion counts are preserved. Plots
show medians and full ranges over five repetitions. The figures should be read
as conditions under which methods gain or regress, rather than evidence for a
universal ranking. An isotropic distribution can acquire arbitrary finite-sample
PCA directions, making rotated boxes inefficient for coordinate widths.

![Gaussian study](../output/research_completion_v1/figures/4_synthetic_gaussian.png)
![Heavy-tail study](../output/research_completion_v1/figures/5_synthetic_heavy_tail.png)
![Geometry explanation](../output/research_completion_v1/figures/6_geometry_illustration.png)

## What the guarantees and measurements establish

Every score is a maximum over all 100 time steps of a fixed normalized residual
norm. Error-region inclusion is a sufficient certificate for flowpipe inclusion.
An error-region miss may still lie inside the inflated surrogate image. A
projected or directional outer-region miss establishes exclusion from that
represented region, subject to numerical tolerances; inclusion in an outer
region does not establish full joint membership. Joint membership of the new
exceptional trajectories is not claimed.

Each fixed score supports marginal calibration under the specified exchangeable
simulator distribution. This is not conditional coverage for every initial state
or a guarantee that every realized calibration pool has conditional 99.99%
coverage. Binomial intervals are per method and pool, not simultaneous across
the whole study. Multiple methods share data; their outcomes are paired.
No distribution-shift extension or general novelty claim is established.

## Reproducibility and presentation use

All 65 Python tests and 18 MATLAB tests pass. Independent MATLAB replay covers
all 130,000 fresh trajectories and all five scores, with maximum difference
3.55e-15. All frozen baseline,
source, model, dataset and output bindings are checked in `verification.json`.
The eight exported figures were visually inspected; PNGs serve slides and SVGs
support resizing and publication layout.

Fresh simulation took 3445.2 cumulative worker seconds across
four processes, excluding process startup. Joint scoring of all five methods
took 20.26 seconds for the
100,000 calibration trajectories and 8.10 seconds for the
30,000 test trajectories, including the directional outer-region checks.
Additional directional optimization took 353.98
seconds with two workers; the synthetic study took 3.92
seconds. The frozen predictor fitting and original coordinate extrema are
reused, so these times are incremental study costs, not full training costs.
Runtime versions are saved in `runtime_environment.json`.

The output directory contains all final score vectors, calibration radii, envelopes,
geometry fits, manifests, source snapshots, solver witnesses and machine-readable
reports. Figures are exported as PNG and SVG. Independent MATLAB score replay and
the final integrity audit are recorded alongside the results. Start a presentation
with the question, show the two-dimensional geometry illustration, explain the
four-way ablation, then show fresh validation and one declared verification
constraint. Use the synthetic and calibration studies to explain scope and limits.

The PDF rubric's eight-paper narrative support is in
[presentation-related-work.md](presentation-related-work.md). The original
[hovering experiment](hover-experiment1-results.md) supplies the contextual
2024/2025 reproduction. No full goal-reaching or powertrain experiment is claimed.
Remaining work for the December 1 update is presentation/report writing and
rehearsal; additional algorithms or benchmarks are future research scope.
