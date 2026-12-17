# Calibrated hover reachability plots

Follow-up, November 4: the [completed reconstructed experiment](hover-experiment1-results.md) now includes the full 2024 author-checkpoint comparison, exact output bounds and 30,000 independent evaluation trajectories. The notes below describe the earlier milestone.

Completed November 3, 2026. The frozen `hover_family_v2` surrogates and training-only
PCA geometry are now calibrated using all 20,000 reserved trajectories. New plots
overlay calibrated projection envelopes on the cached empirical bands of all
42,000 training trajectories. Earlier radius-1 diagnostic plots are preserved.

## Thresholds

Both score functions were fixed using training data before opening calibration
trajectories. Each produces one scalar per complete trajectory: a maximum over all
100 future times and all 12 coordinates. The PCA score uses centered principal
coordinates divided by training-maximum principal scales. The axis ablation uses
uncentered physical residuals divided by their training-maximum magnitudes.

At coverage `delta=0.9999` and shift bound `tau=0`, the
[paper's Equation (4)](https://arxiv.org/html/2505.14935v1#S2.SS3) selects one-based
rank 20,000 from each set of 20,000 scores. No interpolation is used.

| Error construction | Calibrated multiplier | Change in error half-widths from radius 1 |
| --- | --- | --- |
| PCA, blue | 1.2933732363455923 | +29.34% |
| Origin-centered axis ablation, red | 1.2378425694442654 | +23.78% |

The two multipliers are calibrated separately because their score functions differ.
The red construction uses the same 100 surrogates as the blue construction; it is
not the complete 2024 DDReach comparison baseline.

For time step `q`, let `L_q,U_q` be the LP coordinate bounds of the frozen NNV
approximate-star surrogate reachset. The blue bounds are

```
L_q + mu_q - rho_pca * abs(V_q) @ omega_q
U_q + mu_q + rho_pca * abs(V_q) @ omega_q
```

All 12 principal generators contribute. The mean is not scaled. Red bounds add
`+/- rho_axis * origin_axis_scale_q`. Time zero retains the initial support box.
The NNV calculations use one initial box and approximate-star propagation; these
backend choices remain differences from the paper's exact-star experiment.

## Results and interpretation

- PCA error half-widths grow by 29.34%. Full blue envelope widths grow by 2.26%
  to 28.37%, with a median increase of 26.06% across future state/time coordinates,
  because the surrogate contribution is unchanged.
- Both constructions enclose all observed training and calibration coordinate
  ranges, with maximum coordinate violation zero.
- No PCA calibration score exceeds its selected threshold. Since the threshold is
  the maximum calibration score, this is an implementation consistency check.
- The median full blue/red coordinate-width ratio is 1.326. This projection metric
  does not measure the full-dimensional error volume and does not establish the
  paper's claimed tightness improvement against its separate baseline.

The nominal 99.99% coverage refers to marginal whole-trajectory inclusion at the
100 recorded future times, under the conformal sampling assumptions and no shift
between calibration and deployment. It is not a per-initial-state guarantee or a
continuous-time guarantee between recordings. The green bands remain descriptive
training statistics. There is no independent test dataset yet, and containment of
training/calibration samples is not a held-out coverage measurement.

## Verification and provenance

The calibration driver checks dataset/family/geometry manifest bindings, hashes of
all 100 model exports and each calibration chunk, geometry dimensions and basis,
calibration/training chunk disjointness, sample counts, initial support, finite
states, and duplicate initial states. It writes the frozen configuration and source
copies before reading the reserved trajectories. Models and geometry are not
refitted. The driver reads 20 calibration chunks; training files are not opened.
The plotter reuses the integrity-checked training-band cache.

Small end-to-end tests use known scores and a nonexistent training filename to
check split isolation, correct time/coordinate indexing, separate thresholds,
preservation of frozen input bytes, refusal to overwrite, and rejection of
corrupted artifacts or infeasible coverage targets.

All **44 Python tests pass**. `matlab/verify_hover_calibration.m` independently
recomputes every PCA calibration score from all 20 original calibration chunks,
the frozen MATLAB model exports, and the verified MATLAB PCA export. All 20,000
scores and the threshold agree with Python with maximum absolute difference zero.
The MATLAB check covers PCA scores; the axis ablation is checked in Python.
Both generated figures were visually inspected.

Calibration outputs:

```
output/calibration/hover_family_v2_delta_0.9999_tau_0/
    config.json
    source/
    scores.npz
    scores.mat
    report.json
    matlab_validation.json
    calibrated_envelopes.npz
    plot_report.json
    verification.json
```

Figures:

- `output/figures/hover_training_42000_calibrated_bounds.png`
- `output/figures/hover_training_42000_calibrated_bounds_zoom.png`

Commands, starting from the project root:

```
.venv/bin/python python/calibrate_hover.py
MPLCONFIGDIR=/private/tmp/pca-ddreach-mpl .venv/bin/python python/plot_calibrated_reachability.py
/Applications/MATLAB_R2025b.app/bin/matlab -batch "addpath('matlab'); verify_hover_calibration"
MPLCONFIGDIR=/private/tmp/pca-ddreach-mpl .venv/bin/python -m pytest python -q
```

The first command intentionally refuses an existing output directory. Preserve the
completed calibration rather than rerunning it into the same directory. Plotting
can be repeated from the saved scores and frozen inputs. Next, generate separately
seeded evaluation trajectories and assess whole-trajectory inclusion and tightness
without tuning models or geometry against those results.
