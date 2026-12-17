# Ellipsoid-only development pilot

Completed November 12, 2026. This implements the first candidate in the
[conservatism proposal](conservatism-extension-proposal.md). The predeclared primary
width metric improves by **18.24%** against
the frozen reconstructed 2025 box. The calibrated error volume is about
**140.6 times smaller**. These are development results, not a new final
held-out claim or a measured final-flowpipe volume reduction.

## Controlled change

All 100 networks, residual means, full 12D PCA bases, training-maximum scales and
exact surrogate extrema are unchanged. Each trajectory still yields a single
maximum over all 100 future times. The box score takes the infinity norm of the
normalized principal residual; the ellipsoid takes its Euclidean norm. No PCA
direction is dropped. Each fixed score is calibrated independently on the same
existing 20,000 trajectories, using one-based rank 20,000 at target 0.9999 and shift 0.

The radii have different score units and cannot be compared directly as widths.
For direction a, error support is `rho_box * ||diag(omega) V^T a||_1` for the box,
and `rho_ellipsoid * ||diag(omega) V^T a||_2` for the ellipsoid. The fitted mean
is added without scaling. Adding these supports to the same exact surrogate
extrema gives the reported coordinate envelopes. Time zero is unchanged.

## Results table

| Method | Calibrated radius | Normalized integrated width | Relative 12D error volume | Error-region inclusion | Projection inclusion |
| --- | --- | --- | --- | --- | --- |
| Frozen 2025 PCA box | 1.293373 | 1.000000 | 1.000000 | 29,999 / 30,000 | 30,000 / 30,000 |
| Ellipsoid-only pilot | 1.672176 | 0.817593 | 0.007111 | 29,999 / 30,000 | 30,000 / 30,000 |


The primary metric integrates width over 0–5 seconds for each state, divides by
that state's frozen box integral, then averages all 12 dimensionless ratios.
Ellipsoid bounds are narrower at 1045 of
1,200 future state/time coordinates. The median coordinate-width ratio is
0.874869.

| State | Ellipsoid / box integrated width | Width reduction |
| --- | --- | --- |
| x | 0.952444 | +4.76% |
| y | 0.948296 | +5.17% |
| z | 0.907018 | +9.30% |
| u | 0.850674 | +14.93% |
| v | 0.847204 | +15.28% |
| w | 1.033708 | -3.37% |
| roll | 0.580305 | +41.97% |
| pitch | 0.582922 | +41.71% |
| yaw | 1.067417 | -6.74% |
| p | 0.584658 | +41.53% |
| q | 0.584144 | +41.59% |
| r | 0.872329 | +12.77% |


Most states improve, especially roll, pitch and their rates. The w and yaw
integrated widths increase by 3.37% and 6.74%, respectively. No claim of uniform
set containment or dominance is made.

![Comparison](../output/extensions/ellipsoid_pilot_v1/comparison.png)

## Coverage interpretation

The previous calibration and evaluation datasets are now development data for
extension design. No fresh final calibration or final test trajectories were used.
Both error regions include 29,999 of 30,000 development trajectories, but their
exceptions differ: box index 11,941; ellipsoid index
[15643]. Indices are zero-based.
The two-sided descriptive 95% binomial interval for either error inclusion rate
is [99.981429%, 99.999916%]. These intervals are descriptive of exposed data, not
independent post-selection performance guarantees.

All development trajectories satisfy both coordinate envelopes. Projection
containment does not establish full joint membership. The baseline's separately
verified joint-membership certificates remain in the earlier experiment, but
joint membership for the ellipsoid's exception is not checked in this pilot.
Therefore the fair coverage comparison above uses the same sufficient
whole-trajectory error-region event for both methods.

## Runtime and verification

The shared calibration-cohort pass took 2.970 seconds;
the development-evaluation pass took 4.496 seconds.
These passes compute both methods. Shape-specific score work took
0.204 / 0.677 seconds
(box / ellipsoid) on calibration, and
0.300 / 1.014 seconds
on evaluation. Ellipsoid scoring includes geometry validation, so this is not an
optimized norm-throughput benchmark. Both methods reuse the same existing exact
surrogate bounds; no additional surrogate reachability run or retraining was needed.

The original box scores reproduce the saved calibration and evaluation scores
with maximum absolute difference zero, and reconstructed box envelopes reproduce
the frozen result. MATLAB independently checked all 50,000 scores. Maximum box-score difference is 0; maximum ellipsoid-score difference is 6.66e-16.

Analytic tests cover a shifted/rotated ellipse, known extremizing support points,
area, zero-radius/zero-scale behavior, the final time and coordinate, whole-trajectory
scoring, calibration compensation under uniform scale changes, and a real MAT
cohort reader that leaves frozen inputs unchanged and rejects corrupted bytes.
The public-interface tests were run failing before the new behavior was implemented.

## Reproduction and next step

```sh
.venv/bin/python python/ellipsoid_pilot.py
/Applications/MATLAB_R2025b.app/bin/matlab -batch "addpath('matlab');verify_ellipsoid_pilot"
MPLCONFIGDIR=/private/tmp/pca-ddreach-mpl .venv/bin/python python/plot_ellipsoid_pilot.py
MPLCONFIGDIR=/private/tmp/pca-ddreach-mpl .venv/bin/python -m pytest python -q
```

The pilot refuses an existing output directory; use the preserved run for
verification or provide `--output` with a new directory. Plotting can be repeated
from saved artifacts. Outputs are under `output/extensions/ellipsoid_pilot_v1/`,
with frozen configuration, source copies, both score vectors, envelopes, tables
and provenance. Original baseline artifacts are preserved.

This is positive development evidence for the shape-only extension. Freeze the
candidate and tradeoff criteria before using fresh final calibration and test
data. Recalibrate both the baseline and candidate on the same new independent
calibration pool, then evaluate on a fresh common test set. The development gain
must not be reported as independently confirmed until that step is complete.
