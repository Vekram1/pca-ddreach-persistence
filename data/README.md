# Hovering quadcopter data

The inspected DDReach repository contains the simulator and controller but does not contain the `s2s_Data_trajectory_train.mat` / `s2s_Data_trajectory_test.mat` trajectory files named by its generator. Its small 226-byte `Data_discription.mat` is neither of those named trajectory files. Inspection covered the complete pinned repository tree, not every possible external author release.

A pilot batch was generated locally on October 30, 2026 using MATLAB R2025b Update 5 and the recovered controller/dynamics. This is exploratory data for validating the pipeline, not the authors' original dataset or a completed reproduction of the figures.

## Generated files

The `generated/` directory is excluded from Git. To recreate it from the repository root in MATLAB:

```matlab
addpath('matlab');
create_hover_pilot;
```

| File | Contents |
| --- | --- |
| `generated/hover_pilot.mat` | `samples` structure with states, time, initial states, controls, noise, and metadata |
| `generated/hover_pilot_author_format.mat` | `Input_Data` and `Output_Data` in the historical generator's column layout |
| `generated/hover_pilot_manifest.json` | Sampling, controller identity, solver, random seed, dimensions, ranges, and runtime |
| `../output/figures/hover_pilot.png` | All 12 state components across the pilot trajectories; dark line is the sample mean |

The pilot contains **100 trajectories**, each with **12 states** over **five seconds**, recorded at **0.05-second intervals**. There are **101 time points including time zero**. Seed: `20261030` using a local `mt19937ar` stream, with no change to MATLAB's global RNG.

```matlab
loaded = load('data/generated/hover_pilot.mat');
samples = loaded.samples;
% samples.states(state_index, time_index, trajectory_index): 12 x 101 x 100
% samples.initial_states: 12 x 100
% samples.time: 1 x 101
% samples.controls: 3 x 100 x 100, held on successive integration intervals
% samples.derivative_noise: 12 x 100 x 100, held on the same intervals
X = samples.initial_states;          % Predictor inputs
Y = samples.states(:,2:end,:);      % Future states: exclude time zero
% Historical layout, including time zero: 1212 x 100, one trajectory per column
% Y_flat = reshape(Y, 1200, 100);    % Future-only target layout
```

Initial states are uniformly sampled in `[-0.2,0.2]` for the first six coordinates; all remaining coordinates start at zero. Coordinate order is position, body-frame velocity, Euler angles, and angular rates, in groups of three. Use this body-frame convention when reading the plots.

The pilot uses additive Gaussian **derivative noise**, standard deviations `0.05` for the first six coordinates and `0.01` for the last six. Controller output and derivative noise are recomputed every 0.05 seconds and held constant through each `ode45` interval. Measurement noise and normalization are disabled. Solver tolerances are `RelTol=1e-6`, `AbsTol=1e-9`.

This adapts the public generator's 0.1-second update interval to the paper's 0.05-second recording grid. The exact controller/noise update schedule used for the published figures remains unresolved. These settings are explicit pilot choices and must be reconciled before full dataset generation. Refer to [the reference notes](../docs/quadcopter-2024-reference-notes.md) and [artifact provenance](../third_party/ddreach/PROVENANCE.md).

## Checks performed

Five MATLAB tests passed: dataset dimensions/initial bounds/time grid and finite values; deterministic seeds and isolated RNG; identical controller parameters and predictions from the `.mat` and text artifacts; replay of a saved integration interval; and zero-noise/hover-trim behavior. All eight downloaded artifacts match their pinned upstream Git blob identities. The saved primary dataset is reopened and compared with the in-memory batch.

Run the checks with:

```matlab
results = runtests('tests/test_generate_hover_samples.m');
assertSuccess(results);
```

These checks establish basic data integrity and artifact consistency. They do not establish exact agreement with published trajectories. The pilot is not reserved for training, calibration, or final testing; generate independent splits with separately recorded seeds after fixing the simulator configuration. The full Experiment 1 target remains 42,000 training and 20,000 calibration trajectories, plus a separate evaluation dataset.

## November 1 diagnostic comparison

A second batch contains **1,000 fresh trajectories**, seed `20261101`, in `generated/hover_diagnostic_1000.mat`. Its manifest includes our per-time means, standard deviations, and sample ranges. This batch remains outside final training, calibration, and evaluation splits.

Run `create_hover_diagnostic` after adding `matlab` to the path. It creates `output/figures/hover_diagnostic_figure3_scales.png` with Figure 3's state order and vertical limits, and records generation metadata in `generated/hover_diagnostic_1000_manifest.json`. Simulation took approximately 44.38 seconds locally. The qualitative comparison is encouraging; it does not establish exact numerical agreement with the paper. See [the comparison note](../docs/figure3-simulation-comparison.md) for the reference, measured summaries, assumptions, and proposed full dataset generation.

## Full training and calibration dataset

Completed and validated on November 2: **42,000 training** and **20,000 calibration** trajectories under `generated/hover_exp1_v1/`, across four separately seeded parts. The root `manifest.json` and `validation_report.json` confirm completion. Each part has 11 training chunks and five calibration chunks, for 64 chunks overall, totaling approximately 1.20 GiB of MAT files. All 62,000 initial states are distinct, all values are finite, and source/file hashes and array shapes passed validation. Aggregate noise standard deviations are within 0.07% of the configured values. Pilot, visual-diagnostic, and timing-sensitivity samples are excluded. No final evaluation set is generated in this step.

The frozen settings and seed assignments are documented in [the dataset protocol](../docs/hover-dataset-protocol.md). The 0.05-second controller/noise update convention remains an explicit reconstruction assumption. The current generator uses an optimized controller evaluator checked against the original author implementation to absolute tolerance 1e-12; source hashes in each part's configuration identify exactly which implementation produced the data.

The root manifest lists chunk paths, split names, counts, seeds, hashes, and part configurations. `validation_report.json` contains verified counts, aggregate noise statistics, and training state summaries. Read one training chunk with:

```matlab
folder = fullfile('data','generated','hover_exp1_v1');
manifest = jsondecode(fileread(fullfile(folder,'manifest.json')));
trainingChunks = manifest.chunks(strcmp({manifest.chunks.split},'train'));
loaded = load(fullfile(folder,trainingChunks(1).file),'samples');
X = loaded.samples.initial_states;
Y = loaded.samples.states(:,2:end,:); % Exclude time zero from prediction targets
```

To generate or resume sequentially from MATLAB:

```matlab
addpath('matlab');
for part = 1:4
    create_hover_dataset_part(part);
end
finalize_hover_dataset;
plot_hover_dataset_summary;
```

Separate MATLAB batch processes can each generate a different part. The current machine has a parallel license but not Parallel Computing Toolbox installed, so the production run uses four base-MATLAB processes. Completed chunks are checked and reused; changed settings or mismatched hashes are rejected. Files are saved through temporary paths and verified by reopening them.

Rerun integrity checks with `validate_hover_dataset(folder)`. The empirical summary plot is `output/figures/hover_training_42000_summary.png`. Its shading is mean plus/minus two standard deviations, and dashed curves are sampled minima/maxima; these are descriptive statistics rather than reachability bounds.
