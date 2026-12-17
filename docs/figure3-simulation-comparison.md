# Figure 3 simulation check

Date: November 1, 2026.

## Question and decision

The authors' original random samples are not required to generate a new training dataset. The reproduction target is the same simulator, controller, initial distribution, and stochastic sampling procedure. New independent trajectories will differ individually. Matching the published sample count is useful after validating that procedure.

Use a diagnostic batch before committing to 42,000 training trajectories. Keep that batch outside the eventual training, calibration, and evaluation splits. A visual check can reveal a sign, controller, timing, or noise-scale error; visual agreement cannot prove identical distributions or validate the reachability guarantee.

## Reference and comparison method

Reference: [PCA-DDReach, conference PDF](https://neus-2025.github.io/files/papers/paper_93.pdf), Figure 3 on PDF page 13, Table 1, and Appendix A.1. A local copy is under `output/reference/pca-ddreach-conference.pdf`; `output/reference/figure3-paper.png` is a direct rendering of the figure and caption. These outputs are excluded from Git.

Figure 3's green shading depicts training trajectories. Blue and red curves are computed flowpipe boundaries. Compare our simulation lines with the green shading. We have not computed either set of flowpipe boundaries.

Later follow-up: [training-fitted overlays](training-fitted-reachability-plots.md) now combine all 100 final surrogate reachsets with fitted PCA and axis-error boxes over the 42,000 training trajectories. They are explicitly uncalibrated, and the red curve is a same-surrogate ablation rather than the complete published baseline.

The new diagnostic uses 1,000 trajectories, seed `20261101`, and the same simulator as the original 100-trajectory pilot. Its plot uses state order x1 through x12 in a 3-by-4 layout and the vertical limits read from Figure 3. Every diagnostic subplot uses physical time from zero to five seconds; the published x4/x5 horizontal tick labels appear inconsistent, so those labels were not copied. We did not digitize any published curve, infer quantiles from shading opacity, or tune parameters to fit the image.

Recreate the diagnostic in MATLAB from the repository root:

```matlab
addpath('matlab');
create_hover_diagnostic;
```

Outputs:

- `data/generated/hover_diagnostic_1000.mat`: raw trajectories, inputs, controls, noise, and simulator metadata.
- `data/generated/hover_diagnostic_1000_manifest.json`: runtime and our own per-state/time means, standard deviations, sample minima/maxima, and comparison limits.
- `output/figures/hover_diagnostic_figure3_scales.png`: diagnostic trajectories on Figure 3's vertical scales.

## Interpretation and next steps

The 1,000-trajectory diagnostic completed successfully in **44.38 seconds** for simulation, with no MATLAB Code Analyzer findings in the diagnostic script. Visual inspection on Figure 3's vertical scales shows similar qualitative altitude rise/overshoot/settling, horizontal drift, and small angular-state motion. There is no conspicuous sign reversal or qualitatively different altitude transient. This is a preliminary consistency result, not a numerical match to the paper's distribution. Our 1,000 individual lines also use different shading from the paper's density bands.

For a reproducible summary of our data: at five seconds x3 has mean approximately **0.9925** and standard deviation **0.00737**; x9 has standard deviation approximately **0.01459**. No corresponding numerical paper statistics were recovered, so these values are not error measurements against the paper. The reference image cannot establish whether modest offsets or width differences are caused by plotting, sampling, or simulator conventions.

Linear extrapolation of the measured serial simulation runtime gives approximately **31 minutes for 42,000 trajectories**, or approximately **15 additional minutes for 20,000 calibration trajectories**. These are rough estimates excluding saving, validation, training, PCA, and neural-network reachability. They establish that dataset generation is a modest local computation compared with the remaining project work.

Judge the altitude transient/settling, horizontal drift, velocity response, and angular-state scale separately. A difference in rare extrema between 1,000 and 42,000 samples is expected; a different central trajectory or a systematic scale change requires investigation.

The controller/noise update schedule remains an explicit reconstruction assumption: the pilot samples and holds both every 0.05 seconds, adapting the released generator's 0.1-second setting. Validate sensitivity to that convention before freezing the full dataset configuration. Retain the cited noise coefficients and initial distribution rather than adjusting them for visual similarity.

Once the configuration is fixed, generate **42,000 training trajectories**, **20,000 independent calibration trajectories**, and a separate held-out evaluation set. Use distinct recorded seeds for every split, save in restartable chunks, and record the configuration/hash for all chunks. The diagnostic batch is for choosing and checking that configuration and must remain outside the final splits. Training and calibration counts come from the paper's Table 1; the held-out evaluation set is part of our reproduction assessment.

The full simulation budget should be estimated from the measured 1,000-trajectory run, with time for saving and validation added. The plotted sample cloud alone supplies no learned reachable-set bounds.

Follow-up on November 2: the full 42,000 training and 20,000 calibration trajectories were generated and validated after the documented timing-sensitivity decision. Vectorized controller evaluation, checked against the recovered implementation, and four separate MATLAB processes reduced generation to approximately seven minutes per process. This supersedes the earlier serial runtime estimate for the actual production run. See [the dataset protocol](hover-dataset-protocol.md) and `output/figures/hover_training_42000_summary.png` for the completed data and empirical summary. No reachable-set bounds have been computed yet.
