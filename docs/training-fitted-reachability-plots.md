# Training-fitted error bounds on the trajectory plots

Completed November 2, 2026. The 42,000-trajectory plots now include computed surrogate reachability plus fitted error envelopes at all 100 future sample times. Calibration trajectories remain unopened.

## Curves and interpretation

- **Blue:** NNV approximate-star surrogate enclosure plus the full PCA residual box fitted to all 42,000 training trajectories.
- **Red:** the same NNV surrogate enclosure plus an origin-centered, axis-aligned error box using the largest absolute training residual per state/time. This is an ablation on the same surrogate family, not a rerun of the complete 2024 DDReach baseline.
- **Green:** actual pointwise statistics of all 42,000 trajectories: the observed sample range, 5th–95th percentile band, 25th–75th percentile band, and median.

The main plot uses the earlier Figure 3 display ranges where possible and expands an axis if necessary to avoid clipping a computed bound. The zoomed plot uses ranges chosen from the computed envelopes. Lines connect results at the recorded 0.05-second sample times; no between-sample continuous-time guarantee is asserted.

```text
output/figures/hover_training_42000_pca_error_bounds.png
output/figures/hover_training_42000_pca_error_bounds_zoom.png
```

These are **training-fitted envelopes**, with residual radius one. They are not conformally calibrated and do not carry a 99.99% coverage claim. The earlier empirical-summary figure is preserved unchanged. The red/blue roles distinguish PCA from the unrotated-error ablation; the red curve must not be presented as the published paper's 2024 comparison result.

## Reachability and error inflation

Each frozen `hover_family_v2` MAT export maps the original initial state to one 12D future state. NNV 2.0, revision `289a58ec3384784e96c6cf29898764681445021f`, propagates the complete initial box through each model using `approx-star`. Output coordinate extrema use `linprog` over the actual star constraints. The initial domain is [-0.2,0.2] in the first six coordinates and zero in the last six. This run uses one input box, without partitioning.

If the surrogate coordinate bounds are L/U and the fitted PCA parameters are mean mu, basis V, and training maxima omega, the plotted bounds are:

```text
PCA half-width = abs(V) * omega
blue lower = L + mu - PCA half-width
blue upper = U + mu + PCA half-width

axis scale = max_training abs(simulated state - surrogate prediction)
red lower = L - axis scale
red upper = U + axis scale
```

This uses the exact coordinate support of the PCA box and the addition of supports under a Minkowski sum. All PCA directions contribute; no direction is truncated. At time zero, both enclosures are the known initial box, with no fitted residual inflation.

The 100 raw surrogate star sets are retained for subsequent calibration/inflation work. The current plots show their coordinate projections combined with training-fitted error supports; they do not assert measured joint star membership from projection plots alone.

## Observed result and checks

Both blue and red envelopes enclose the observed coordinate ranges of all 42,000 training trajectories at every plotted time. The maximum coordinate violation is zero for both. This check uses the actual training arrays rather than sampling a few plotted trajectories.

In this same-surrogate comparison, the PCA envelope's projected widths exceed the axis-error envelope's widths: the PCA/axis ratio ranges from 1.012 to 2.578 across future state/time coordinates, median 1.262. This makes the [previous geometry finding](pca-residual-geometry.md) visible: much smaller full 12D error volume does not ensure smaller one-state projections. These results do not establish the relative conservatism of the final calibrated method or the complete 2024 baseline.

The reachability adapter passed two analytic MATLAB examples, including `relu(x)+relu(-x)` on [-1,2]. Its correct LP output range is [0,2]; ignoring the star constraints would instead return [0,3]. This regression verifies that the plotted surrogate extrema use LP-tightened bounds. The second example checks output offsets and mixed active/inactive ReLUs.

For every final model, saved prediction fixtures, all 64 initial-box corners, and the center have explicit predicate witnesses in its NNV star. Across 32,100 inputs, reconstruction errors are below 1.12e-15, constraint violations below 1.00e-15, and coordinate-bound violations zero. Computing and checking all 100 reachsets took approximately 17 seconds locally, excluding MATLAB startup. The stored cache is hash-verified on reuse. All 15 Python and 16 MATLAB regression tests pass; counts, commands, and figure hashes are retained in `verification.json`.

## Artifacts and commands

```text
output/reachability/hover_family_v2_training/
  surrogate_stars.mat              # All 100 NNV star sets
  bounds.mat                       # Raw surrogate extrema and time grid
  report.json                      # Solver/source/model provenance and witness checks
  training_envelopes.npz            # Blue/red bounds and empirical training bands
  training_envelope_report.json     # Enclosure checks and plot provenance
  verification.json               # Regression results and final figure hashes
```

The reports bind the frozen model family, PCA geometry, dataset manifest, NNV source, numerical bounds, and plotting implementation by SHA-256. The Python plotting stage loads only the 44 training chunks. The MATLAB reachability stage does not read any trajectory files. Neither stage opens calibration chunks or changes the fitted models/PCA geometry.

From the repository root, compute or verify the reachability cache in MATLAB:

```matlab
addpath('matlab');
compute_hover_surrogate_reachsets;
```

Generate both figures and numeric envelopes:

```sh
.venv/bin/python python/plot_training_reachability.py
```

The cache rejects changed model, geometry, source, or artifact bytes. The plotter replaces its own derived plots and numeric report on rerun. Existing training datasets, frozen model/PCA artifacts, and the earlier empirical-summary plot are preserved.
