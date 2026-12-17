# Four-way geometry ablation

Completed November 13, 2026. This is a development comparison on the reconstructed
hovering benchmark. It isolates original-state versus PCA coordinates and box
versus ellipsoid constraints. No new networks or surrogate extrema were fitted.
There is no uniformly best method across the reported metrics.

## Controls and scale fitting

Every variant uses the same 100 frozen predictors and the same residual mean at
each time. PCA variants retain all 12 frozen basis directions and training-maximum
principal scales. Original-axis variants use the identity basis and the maximum
absolute centered physical residual in each coordinate, fitted from all 42,000
training trajectories. These scales were frozen before accessing calibration
trajectories and reproduce the cached centered-axis scales with maximum difference
0.

The scale rule is therefore identical in each frame. This compares PCA-oriented
geometry including its corresponding fitted scales, rather than rotating a box
while incorrectly retaining scales defined in a different coordinate system.
The original-axis box is centered at the shared fitted mean. It is not the
origin-centered ablation in earlier plots and is not the monolithic 2024 baseline.

All four methods use the same exposed 20,000 development-calibration trajectories.
Each separately selects rank 20,000 at nominal coverage 0.9999 and shift zero.
Each calibration score is one maximum across the entire 100-step trajectory,
using either the largest normalized component or the normalized Euclidean length.

## Results

Width scores and per-time error volumes are normalized against PCA box = 1.
Width score averages the 12 ratios of integrated coordinate widths. The volume
entry is the median ratio over the 100 future times. These are different metrics;
none is an estimate of the final flowpipe's full-dimensional volume.

| Coordinates / shape | Width score | Median 12D error volume | Error-region misses | Projection misses |
| --- | --- | --- | --- | --- |
| State-axis box | 0.674692 | 20.750894 | 8 / 30,000 | 2 / 30,000 |
| State-axis ellipsoid | 0.898245 | 1.155475 | 11 / 30,000 | 0 / 30,000 |
| PCA box (2025) | 1.000000 | 1.000000 | 1 / 30,000 | 0 / 30,000 |
| PCA ellipsoid (pilot) | 0.817593 | 0.007111 | 1 / 30,000 | 0 / 30,000 |


![Comparison](../output/extensions/geometry_ablation_v1/comparison.png)

| State | State-axis box | State-axis ellipsoid | PCA box | PCA ellipsoid |
| --- | --- | --- | --- | --- |
| x | 0.88725 | 1.03352 | 1.00000 | 0.95244 |
| y | 0.85009 | 0.97251 | 1.00000 | 0.94830 |
| z | 0.77072 | 0.97066 | 1.00000 | 0.90702 |
| u | 0.76250 | 0.94224 | 1.00000 | 0.85067 |
| v | 0.73406 | 0.89606 | 1.00000 | 0.84720 |
| w | 0.88745 | 1.10080 | 1.00000 | 1.03371 |
| roll | 0.43968 | 0.66523 | 1.00000 | 0.58031 |
| pitch | 0.43577 | 0.66125 | 1.00000 | 0.58292 |
| yaw | 0.78751 | 1.19778 | 1.00000 | 1.06742 |
| p | 0.43960 | 0.66552 | 1.00000 | 0.58466 |
| q | 0.43283 | 0.65564 | 1.00000 | 0.58414 |
| r | 0.66883 | 1.01773 | 1.00000 | 0.87233 |


## What this says about PCA

The original-axis box gives the smallest one-dimensional coordinate widths in
this run. PCA is not required to minimize that metric. However, that box's median
12D error volume is 20.75 times the PCA
box's volume, and much larger than the PCA ellipsoid's volume. A narrow marginal
interval can coexist with a large joint region because it ignores correlation.

Within ellipsoids, PCA improves every state's integrated width over the
original-axis ellipsoid. The mean of those paired per-state width ratios is
0.907506,
about 9.25% narrower.
The median error-volume ratio is
0.006154, or about
162.5 times smaller.
This directly shows that the ellipsoid pilot did not make PCA redundant on this
benchmark. The mean of paired state ratios differs from the ratio of two mean
normalized scores; both are defined explicitly to avoid switching denominators.

Within original axes, changing the box to an ellipsoid increases every physical
coordinate's error half-width. This is predictable, not a numerical surprise:
with a diagonal shape in the original coordinates, support along state j is
`rho * scale_j` for either shape, while each L2 trajectory score is at least its
L-infinity counterpart, so the calibrated L2 radius cannot be smaller. Rotation
allows the ellipsoid's square-root-of-squares support to improve some physical
directions relative to a box's sum-of-absolute-contributions support.

The PCA ellipsoid has much smaller error volume and narrower average widths than
the PCA box, but does not dominate the original-axis box on width. This is a
shape/orientation tradeoff, not evidence that every extra geometric ingredient
must improve every measure of conservatism.

## Coverage and limits

Both data pools are development data; no fresh final calibration/test pool has
been generated for this ablation. The original-axis box has 8 sufficient
error-region misses and 2 projected-flowpipe misses. The original-axis ellipsoid
has 11 error-region misses but no projection misses. Both PCA variants retain
the previous single error-region miss, with different exceptional trajectories.

An error-region miss is not necessarily a flowpipe miss. A projection miss does
prove exclusion from the represented flowpipe, up to the stated numerical checks.
Thus at least two development trajectories are outside the original-axis-box
flowpipe, but joint membership of its remaining exceptional cases and the new
ellipsoid exceptions was not computed. Do not turn error-region miss counts into
full joint-flowpipe failure counts. The original-axis-box projection rate is still
99.9933%, illustrating why a few misses alone do not establish failure of a
99.99% nominal procedure.

All four constructions use a conformal score that is mathematically eligible for
marginal calibration when frozen before independent calibration. A single realized
calibration pool does not guarantee conditional coverage of 99.99% for that exact
realized region. The exposed development outcomes neither establish general
superiority nor invalidate the marginal conformal argument. Fresh paired
calibration/testing and repeated calibration draws are needed before selecting
and reporting a final improvement.

## Verification and reproducibility

The two PCA variants reproduce the earlier pilot's scores and envelopes exactly
within the numeric checks; the saved development score differences are zero.
Independent MATLAB verification recomputed the axis scales from all 42,000 training trajectories and all four scores on 50,000 development trajectories. Maximum scale difference is 0; maximum score difference is 6.66e-16.

New tests cover the shared fixed center, consistent original-axis scale fitting,
hand-computed scores in rotated and unrotated frames, one maximum per whole
trajectory across all recorded times, and rejection of corrupted MAT chunks.
The behavior tests failed on missing calculations before implementation.

```sh
.venv/bin/python python/geometry_ablation.py
/Applications/MATLAB_R2025b.app/bin/matlab -batch "addpath('matlab');verify_geometry_ablation"
MPLCONFIGDIR=/private/tmp/pca-ddreach-mpl .venv/bin/python python/plot_geometry_ablation.py
MPLCONFIGDIR=/private/tmp/pca-ddreach-mpl .venv/bin/python -m pytest python -q
```

The driver refuses existing output directories. Use the preserved completed run
for verification or set a new `--output` path. Numeric arrays, source snapshots,
configuration, all scores, envelopes, detailed tables and hashes are retained in
`output/extensions/geometry_ablation_v1/`. No frozen baseline artifact was changed.

The next scientific decision is which downstream task defines useful tightness:
coordinate constraints, joint state geometry, or temporal properties. Freeze the
desired objective and candidate before fresh final validation. Candidate B is a
separate localization hypothesis and is not needed to explain these results.
