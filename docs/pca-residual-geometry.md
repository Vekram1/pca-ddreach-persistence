# Training-residual PCA geometry

Completed November 2, 2026. All 100 time-local, full 12D geometries are fitted to the 42,000 training trajectories using the frozen `hover_family_v2` refits. No calibration trajectory was opened. Outputs are in `output/pca/hover_family_v2/`.

## Definition and implementation

Implemented [PCA-DDReach Section 3.2, Equations 10–13 and 17](https://arxiv.org/html/2505.14935v1#S3.SS2). For each future step q, with N training examples:

```text
E_i = simulated_state_i - frozen_surrogate(initial_state_i)
mu = mean_i(E_i)
C = sum_i ((E_i-mu)(E_i-mu)^T) / N
V = full orthonormal eigenbasis of C, ordered by decreasing eigenvalue
r_i = V^T (E_i-mu)
omega_j = max_i abs(r_ij)
```

The covariance uses N, not N−1. PCA uses the original physical coordinates, without standardizing the states. All 12 directions are retained. Omega is a training maximum, not a standard deviation, and is separate from the training-loss alpha parameters. The inverse map is `E = mu + V*r`.

Eigenvector signs use the largest-magnitude component positive. Exact zero scales retain their direction: zero projected error contributes zero to the normalized score; nonzero error contributes infinity. This explicit degenerate-case rule is an implementation extension. The actual dataset has no zero scales and no rank-deficient covariance blocks. No regularization or scale floors were needed.

The future whole-trajectory score is the maximum of `abs(r)/omega` over all 100 steps and all 12 coordinates. It is implemented and tested, but has only been evaluated on training data here. The calibration threshold is not fitted.

## What the fitted errors show

The residual variance becomes concentrated in fewer directions over time, in the state units used by the simulator:

| Time | Variance in first two PCs | PCs needed for 99% variance | PCA / centered-axis 12D training volume |
| --- | --- | --- | --- |
| 0.05 seconds | 48.70% | 6 | 0.88796 |
| 2.50 seconds | 86.45% | 6 | 0.03069 |
| 5.00 seconds | 96.02% | 5 | 0.01690 |

At 2.5 and 5 seconds, the leading directions mainly mix x/y position errors with u/v body-velocity errors. At 5 seconds, for example, PC1's largest coefficients are y=0.734, x=−0.604, v=0.242, and u=−0.196; PC2 is dominated by x/y with corresponding u/v contributions. These are covariance directions in the original mixed state units. Their explained-variance percentages are unit-dependent and do not justify dropping the other states.

There is also strong angular coupling. Roll/roll-rate and pitch/pitch-rate error correlations settle near −0.90. The strongest observed absolute correlation is 0.90745 between pitch and q at 4.15 seconds. PCA removes the sample covariance correlations numerically: the largest remaining principal-coordinate correlation is 2.68e−13.

Mean offsets are present but moderate. The largest absolute mean divided by its coordinate's residual SD is 0.377, for u at 0.15 seconds. The fitted means are saved and must be added back when constructing physical error sets.

Every covariance has numerical rank 12. The maximum covariance condition number is approximately 7.81e4. The positive training maxima range from 0.001903 to 0.63031 across different directions and times; those numbers mix physical units and should not be compared as a single state-error scale.

## Smaller volume does not imply narrower state projections

For this diagnostic only, compare two training enclosures at radius one, built from exactly the same frozen-model residuals:

```text
PCA:            mu + V * diag(omega) * [-1,1]^12
Centered axes:  mu + diag(max_i abs(E_i-mu)) * [-1,1]^12
```

The PCA box has smaller 12D volume at 99 of 100 time steps. The median PCA/axis volume ratio is 0.02718: approximately 2.7% of the axis-box volume, or about 37 times smaller. At 5 seconds it is about 59 times smaller. At 0.10 seconds, however, PCA's volume is 1.807 times larger. PCA is not a minimum-volume bounding-box optimizer.

The physical-coordinate projections show a different result. The projected x widths are 1.13–2.40 times the centered axis-box widths; y widths are 1.15–2.65 times as large. At 5 seconds, the factors are 1.22 and 1.60, respectively. The x/y projected-area ratio at that time is about 1.04. At 2.5 seconds, the roll/p projected-area ratio is about 1.41 despite the much smaller 12D volume.

This is not an orientation or plotting error. The exact support of the full PCA box along a direction a is:

```text
center = a^T mu
half_width = sum_j abs(a^T V_j) * omega_j
```

All 12 principal generators contribute to a two-state projection, producing a zonotope. The plot includes their complete convex hull. A centered coordinate box already gives the narrowest symmetric coordinate intervals around this particular center that enclose all training samples. A different training enclosure can have lower total volume while projecting to wider intervals.

The comparison above is an uncalibrated geometry ablation, not the complete 2024 DDReach baseline, not a calibrated prediction region, and not a Figure 3 reproduction. Separately calibrated scores and surrogate reachability are still needed to assess final flowpipes. In particular, the median training trajectory score is 0.750 and its upper training quantiles equal one by the training-maximum construction; those are not coverage estimates.

## Checks and provenance

Thirteen Python tests pass across the project. New checks include a shifted correlated example with known population eigenvalues and training maxima, exact support bounds, projected area including generators from unplotted dimensions, full reconstruction, zero-scale handling, a trajectory-wide maximum score, and a training-only pipeline test whose calibration filename does not exist. Corrupted frozen model exports are rejected.

MATLAB independently reopened exactly the 44 training chunks, verified their hashes, reevaluated all frozen surrogate predictions, and recomputed every residual mean, covariance, principal-coordinate maximum, and training trajectory score across all 42,000 trajectories. Maximum MATLAB/Python differences:

| Quantity | Maximum absolute difference |
| --- | --- |
| Residual means | 1.03e−16 |
| Covariance entries | 2.12e−16 |
| Principal-coordinate training maxima | 0 |
| Saved principal-coordinate fixtures | 0 |

The Python full-data reconstruction error is at most 1.67e−15. All training points satisfy the radius-one PCA enclosure, as required by the definition of omega. The Python fit and artifact generation took about 6.29 seconds; the independent MATLAB pass took about 14.48 seconds, excluding its initial source/model setup. These are local execution measurements, not paper-runtime comparisons.

Artifacts:

```text
output/pca/hover_family_v2/
  config.json, source/         # Model/data/source hashes and fitting policy
  manifest.json               # Complete fit and artifact hashes
  geometry.npz                # Means, bases, eigenvalues, omegas, covariance
  geometry.mat                # MATLAB layout and cross-language fixtures
  report.json                 # Per-time diagnostics
  summary.json                # Aggregate findings
  training_scores.npy         # Descriptive training-only trajectory scores
  plot_samples.npz            # Seeded training residual subset for plotting
  geometry_summary.png
  residual_examples.png
  matlab_validation.json
```

NumPy layout is `mean[step,state]`, `basis[step,state,principal_direction]`, and `omega[step,principal_direction]`. MATLAB layout is `mean(state,step)`, `basis(state,principal_direction,step)`, and `omega(principal_direction,step)`. Basis vectors are columns in both layouts. Geometry is keyed to the final family's manifest and exact MAT export hashes.

Commands from the repository root:

```sh
.venv/bin/python -m pytest python -q
.venv/bin/python python/fit_pca_geometry.py
.venv/bin/python python/plot_pca_geometry.py
```

The fitted output already exists; the fitter refuses to overwrite it. Use a new `--output` directory for a fresh fit. Plot generation can be repeated in place.

```matlab
addpath('matlab');
verify_residual_geometry;
```

Next, freeze these fitted geometry/model artifacts and implement the finite-sample trajectory-score calibration checks before opening calibration trajectories. Do not change the geometry based on calibration results.
