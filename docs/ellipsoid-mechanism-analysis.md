# Why the ellipsoid pilot changes the region size

Analysis of the frozen development pilot. No models, shapes, radii or datasets
were changed. The identity below reproduces all 1,200 measured coordinate-width
ratios with maximum absolute error 2e-15.

## The actual geometric change

In normalized principal coordinates z, the box permits each component independently
up to +/- 1.293373. The ellipsoid constrains the combined Euclidean length to
1.672176. Thus the new set cuts off many combinations where several components
are large at once, while allowing a larger error along a single principal axis.
The sets are not nested, and they miss different development trajectories.

The calibrated radius increases by 29.29%. The width improvement
therefore comes from shape, not from using a smaller calibrated scalar.

For a physical direction a, set `g = diag(omega) V^T a`. The centered error
half-widths are

```
h_box = rho_box * sum_j abs(g_j)
h_ellipsoid = rho_ellipsoid * sqrt(sum_j g_j^2)
```

The box maximizer sets every contributing principal component to its favorable
limit at once. The ellipsoid maximizer must share a combined-error budget among
them; Cauchy-Schwarz gives the square-root expression exactly. Define the
descriptive effective contribution count `n=(||g||_1/||g||_2)^2`. This is not the
number of retained PCs or an explained-variance statistic; all 12 PCs are retained.
The error-width ratio is exactly `1.292880/sqrt(n)`. Here it is smaller than
one if n exceeds 1.671538.

Roll/pitch and their rates typically mix about five effective principal
contributions, so their error supports shrink substantially. w and yaw have
roughly one to one-and-a-half effective contributions; the larger radius often
wins, causing a wider error projection. The graph shows all measured directions
on the predicted curve.

## Why final bound improvements differ by state

The final coordinate width is `surrogate_width + 2*error_half_width`. The surrogate
term is identical in both methods. At every coordinate/time the exact identity is

```
new_width/old_width = 1 - f*(1 - h_ellipsoid/h_box)
f = 2*h_box / old_width
```

The following table uses integrated widths over the full horizon, consistently
with the primary metric. It does not mix pointwise medians with integrals.

| State | Original width from error | Ellipsoid/box error width | Ellipsoid/box final width |
| --- | --- | --- | --- |
| x | 38.6% | 0.8769 | 0.9524 |
| y | 37.9% | 0.8635 | 0.9483 |
| z | 60.3% | 0.8458 | 0.9070 |
| u | 57.4% | 0.7397 | 0.8507 |
| v | 56.9% | 0.7314 | 0.8472 |
| w | 51.2% | 1.0659 | 1.0337 |
| roll | 98.2% | 0.5726 | 0.5803 |
| pitch | 98.6% | 0.5769 | 0.5829 |
| yaw | 98.0% | 1.0688 | 1.0674 |
| p | 98.3% | 0.5774 | 0.5847 |
| q | 98.4% | 0.5773 | 0.5841 |
| r | 98.4% | 0.8702 | 0.8723 |


For x, the error part accounts for only 38.6% of integrated original width.
Reducing that part by 12.3% therefore reduces total width by about 4.76%.
For roll, the error part accounts for 98.2%; a 42.7% error-width reduction therefore
gives about a 42.0% final-width reduction. w and yaw increase rather than improve.

![Geometry and attribution](../output/extensions/ellipsoid_pilot_v1/mechanism/attribution.png)

## Why the 12D volume ratio is much more dramatic

Because centers, bases and scales are identical, the volume ratio simplifies to

```
Vol(ellipsoid)/Vol(box) = [Vol(unit 12-ball)/2^12] * (rho_ellipsoid/rho_box)^12
                       = 0.000325992 * 21.812082
                       = 0.007110562
```

The unit-ball-versus-cube geometry removes most high-dimensional corner volume.
Recalibration increases volume by a factor of 21.81, but the
result is still about 141 times smaller than the box's error volume. This is not
a 141-fold reduction in final flowpipe volume, which has not been computed.

Every normalized box corner has L2 length 4.480376, whereas the largest
observed calibration L2 length is 1.672176. That explains why this particular
calibration pool permits a much smaller combined-error budget than the box's
corners. It does not prove that the discarded combinations are impossible or
that the radius ratio will remain stable on new calibration draws.

## What to do next

Candidate A now has an exact mechanistic explanation for this run. The unresolved
question is statistical stability of the calibrated-radius ratio and coverage,
not an unexplained change inside the neural predictor. Freeze the shape-only
candidate and evaluate it with fresh paired calibration/testing, ideally checking
several independent calibration pools. Keep the w/yaw regressions visible.

Candidate B addresses a different issue: variation of residual bias/spread with
initial state. A training/development-only heterogeneity diagnostic should justify
it before implementing localized geometry. Its effect should be evaluated
separately, preserving the existing shape-only comparison.
