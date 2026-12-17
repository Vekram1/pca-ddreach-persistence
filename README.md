# Calibrating PCA-DDReach for Persistent Disturbances

[Paper](https://vikramoddiraju.com/public_assets/pca-ddreach-paper.pdf) · [Presentation](https://vikramoddiraju.com/public_assets/pca-ddreach-slides.pdf)

How well does a flowpipe calibrated on independent disturbances cover flights when disturbances persist? On a simulated 12-state hovering quadcopter, at least 371 of 2,000 flights with persistent torque left the original flowpipe. The recalibrated directional set covered 1,966 of those flights. Its time-integrated state bands were 35.2% narrower on average than uniform expansion across the four modeled conditions.

## Code and results

- [Persistence simulator](output/research_mismatch_v1/simulate_persistent_hover.m) and [calibration scores](python/regime_calibration.py)
- [Main experiment](output/targeted_reachability_v1/replay.py), [protocol](output/targeted_reachability_v1/protocol.json), [results](output/targeted_reachability_v1/RESULTS.txt) and [summary](output/targeted_reachability_v1/summary.json)
- [Independent repeat and stronger persistence tests](output/targeted_reachability_replay_v1/coverage.csv)

The original-flowpipe counts in the first coverage CSV precede the supplemental [membership checks](output/targeted_reachability_v1/nominal_flowpipe_witnesses.json). Unresolved membership does not count as a confirmed escape.

## Running the study

Use Python 3.12 and MATLAB R2025b. From the repository root, set up the Python environment and retrieve the pinned DDReach simulator dependencies from upstream.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-training.lock.txt
.venv/bin/python third_party/ddreach/fetch.py
export PYTHONPATH=python
.venv/bin/python -m pytest -q python
```

The repository includes the fitted networks, geometry, bounds and calibration artifacts used for evaluation. Large simulated flight datasets are excluded. In MATLAB, run `addpath('matlab'); generate_persistence_inputs` from the repository root to generate missing inputs. Then run the following commands in the same shell as above. These commands update the evaluation files in place.

```sh
.venv/bin/python output/targeted_reachability_v1/replay.py evaluate
.venv/bin/python output/targeted_reachability_replay_v1/evaluate.py
```

The sections below document earlier reproduction and geometry experiments. Some links refer to local generated outputs excluded from this repository.

# PCA-DDReach reproduction

Research reproduction of PCA-DDReach, targeting November 24, 2026.

## Current status

As of **November 24, the final research experiment suite is complete**. The [final results report](docs/final-research-results.md) covers five fixed geometries, five independent 20,000-trajectory calibration pools, a fresh 30,000-trajectory test set, 26 verification directions and 120 controlled synthetic cases. The primary PCA ellipsoid reduces mean normalized integrated width by **16.46%** and median error volume by about **97×** versus the recalibrated PCA box. Compared with the state-axis box, it gives stronger boundary certificates in **12 of 14 coupled directions**, while the state-axis box has narrower coordinate bands overall. All **65 Python and 18 MATLAB tests** pass; independent MATLAB replay verifies all 130,000 new trajectories. Eight PNG/SVG figures, CSV tables, source snapshots, binomial coverage intervals and integrity checks are saved under `output/research_completion_v1/`. The [eight-paper related-work notes](docs/presentation-related-work.md) support the December 1 update. Remaining work is writing, slide preparation and rehearsal.

As of **November 4, the reconstructed hovering quadcopter Experiment 1 is complete**: 42,000 training trajectories, 20,000 calibration trajectories, 30,000 independent evaluation trajectories, and a 2024 DDReach comparison using a pinned author checkpoint. Both constructed flowpipes contain all 30,000 evaluation trajectories, including direct joint-membership checks for the few residual-region exceptions. PCA has a median full coordinate-width ratio of 0.5506 versus the reconstructed baseline and a median calibrated 12D error-volume ratio of 0.0004260.

See the [full experiment report](docs/hover-experiment1-results.md), [final comparison figure](output/figures/hover_experiment1_comparison.png), and [machine-readable results](output/experiment1/results.json). Validation includes 51 Python tests, 18 MATLAB tests, independent full calibration verification, all 64 baseline NNV partitions, and 2,400 globally optimized PCA surrogate output extrema with zero reported solver gap. Exact MILP output bounds replace explicit NNV exact-star enumeration; simulator timing, training-loss, baseline interpolation and author-checkpoint provenance remain documented reconstruction assumptions. These results complete the hovering experiment on the reconstructed benchmark, rather than establish identical author results or completion of the other two paper experiments.

On **November 12**, the [ellipsoid-only development pilot](docs/ellipsoid-pilot-results.md) reduces the predeclared normalized integrated-width metric by **18.24%** versus the frozen 2025 box, using the same predictors, PCA centers/bases/scales and exact surrogate extrema. Both error regions include 29,999 of the 30,000 exposed development trajectories. The w/yaw widths increase 3.37%/6.74%; fresh final calibration and testing remain pending. All 57 Python tests pass, and MATLAB independently verifies all 50,000 development scores.

On **November 13**, the [four-way geometry ablation](docs/geometry-ablation-results.md) isolates state-axis/PCA coordinates and box/ellipsoid shape with the same training-scale rule. The state-axis box has the narrowest coordinate bands; the PCA ellipsoid has the smallest 12D error volume. Among ellipsoids, PCA reduces mean paired coordinate width by **9.25%** and median error volume by about **162.5×**. These development results establish a tradeoff, not a universal winner. All **60 Python tests** pass; independent MATLAB checks reproduce the scales and all four methods' 50,000 development scores within 6.7e-16. Fresh final validation remains pending.

- [Data guide and loading examples](data/README.md)
- [Frozen dataset protocol and seed assignments](docs/hover-dataset-protocol.md)
- [Reproduction plan](docs/pca-ddreach-reproduction-plan.md)
- [Proposed conservatism extensions and comparison protocol](docs/conservatism-extension-proposal.md)
- [Conservatism related-work and validity audit](docs/conservatism-related-work-audit.md)
- [Why the ellipsoid changes widths: exact mechanism and attribution](docs/ellipsoid-mechanism-analysis.md)
- [Four-way geometry ablation: what PCA and ellipsoid shape each contribute](docs/geometry-ablation-results.md)
- [Source/artifact audit](docs/pca-ddreach-source-audit.md)
- [2024 quadcopter reference notes](docs/quadcopter-2024-reference-notes.md)
- [Figure 3 diagnostic comparison](docs/figure3-simulation-comparison.md)
- [Training-loss search across paper versions and artifacts](docs/pca-ddreach-training-loss-search.md)
- [Selected quantile-loss training protocol](docs/surrogate-training-protocol.md)
- [First surrogate training results and commands](docs/single-segment-training-results.md)
- [Endpoint training and NNV backend checks](docs/endpoint-training-and-nnv-smoke.md)
- [Complete surrogate-family training, selection revision, and results](docs/surrogate-family-training.md)
- [Fitted PCA residual geometry and findings](docs/pca-residual-geometry.md)
- [Training-fitted reachability/error plots and reproduction commands](docs/training-fitted-reachability-plots.md)

The generated files live in `data/generated/hover_exp1_v1/`, with a root manifest and validation report. Generated datasets, plots, and logs are excluded from Git. Source scripts and seed assignments support regeneration.

## MATLAB

From the repository root:

```matlab
results = runtests('tests');
assertSuccess(results);
addpath('matlab');
for part = 1:4
    create_hover_dataset_part(part); % Resumes existing, verified chunks
end
finalize_hover_dataset;
plot_hover_dataset_summary;
```

Four separate MATLAB batch processes can generate different parts concurrently. Base MATLAB is sufficient for data generation. Surrogate learning uses the project Python environment, and the pinned NNV subset uses the installed Optimization Toolbox. Upstream artifact provenance is recorded in [third_party/ddreach](third_party/ddreach/PROVENANCE.md).

## Surrogate family

The complete, resumable selection/refit run is already saved locally:

```sh
.venv/bin/python python/train_family.py --workers 4
.venv/bin/python python/plot_family_training.py
```

Rerunning verifies completed artifacts before skipping their training. MATLAB export validation is `addpath('matlab'); verify_surrogate_family;`. See the family-training guide for the exact split, checkpoint criterion, full-data refit rule, and interpretation of development metrics.
