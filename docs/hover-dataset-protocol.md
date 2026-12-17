# Experiment 1 dataset protocol

Frozen on November 1, 2026 for the local PCA-DDReach hovering reproduction.

## Completion record

Completed and validated on November 2, 2026: **42,000 training + 20,000 calibration trajectories**, 64 chunks, approximately **1.20 GiB** of MAT files. Four MATLAB processes completed their partitions in approximately 6.7–7.0 minutes each. The final validation reopened every chunk, confirmed 62,000 distinct initial states, and checked shapes, finite values, bounds, time grids, seeds, configuration hashes, and source hashes. Python independently verified all 64 chunk SHA-256 values and counts.

Aggregate derivative-noise standard deviations agree with the configured values within 0.07%. The training altitude at five seconds has mean approximately 0.99217 and standard deviation 0.00749. These are descriptive simulation statistics, not coverage certificates or numerical agreement measurements against the paper. All 10 MATLAB tests passed, including a regression for joining the four dataset parts, and the final MATLAB source analyzer checks were clean.

## Scope and timing decision

Generate 42,000 training trajectories and 20,000 calibration trajectories. These are fresh simulations, separate from the 100-trajectory pilot, 1,000-trajectory visual diagnostic, and 100 paired timing-sensitivity cases. No independent final evaluation set is generated in this step.

Use the recovered DDReach controller/dynamics with a five-second horizon and 0.05-second recording, controller-update, and process-noise-update intervals. Each trajectory contains its initial state plus 100 future states. Noise is Gaussian derivative noise, held within each integration interval; measurement noise is disabled. Initial positions and body velocities are uniform in [-0.2,0.2], with zero initial Euler angles and angular rates. `ode45` uses relative tolerance 1e-6 and absolute tolerance 1e-9. The derivative-noise standard deviations are 0.05 for the first six coordinates and 0.01 for the remaining six.

The exact published controller/noise update schedule has not been recovered. This dataset is a reconstruction with an explicit timing assumption. The paired timing check showed a final yaw-rate standard deviation of approximately 0.00503 for 0.05-second holds and 0.00682 for 0.1-second holds over 100 cases. For that noise-driven integrator, the theoretical values are 0.005 and 0.00707 respectively. Thus changing the hold interval changes the stochastic process even when the noise covariance coefficients remain the same. We retain 0.05 seconds to match the paper's recording grid, without claiming that this recovers the authors' undocumented update schedule.

The timing report is `data/generated/hover_timing_sensitivity.json`. The diagnostic does not optimize parameters against the published figure.

## Data organization and random streams

Root: `data/generated/hover_exp1_v1/` (excluded from Git).

Four local MATLAB batch processes each generate 10,500 training and 5,000 calibration trajectories. Each part contains 11 training chunks (ten of 1,000 plus one of 500) and five calibration chunks of 1,000. There are 64 chunks in total. This uses base MATLAB and does not require Parallel Computing Toolbox, which is not installed on the current machine despite an available license.

| Part | Training chunk seeds | Calibration chunk seeds |
| --- | --- | --- |
| part_01 | 421001–421011 | 621001–621005 |
| part_02 | 422001–422011 | 622001–622005 |
| part_03 | 423001–423011 | 623001–623005 |
| part_04 | 424001–424011 | 624001–624005 |

Every chunk uses a local `mt19937ar` stream with its recorded seed. Scheduling does not alter the resulting chunk samples. The seed assignments are disjoint; tests also check for duplicate initial states across the completed splits. These checks detect accidental data reuse, not mathematical independence of pseudorandom numbers.

Each part has a frozen `dataset_config.json`, a `manifest.json`, and one `.mat` plus `.mat.json` record per chunk. Configuration files hash the simulator source, optimized controller evaluator, recovered controller, and vendor dynamics/evaluator files. Chunk records contain SHA-256 hashes, sample counts, seeds, split names, and generation runtimes. The root manifest is written only after all parts are complete and the dataset passes final validation.

The optimized sigmoid controller is checked against the author evaluator to absolute tolerance 1e-12. The recovered vendor files remain unchanged.

## Reproduce or resume

From the repository root in MATLAB:

```matlab
addpath('matlab');
for part = 1:4
    create_hover_dataset_part(part);
end
finalize_hover_dataset;
```

This runs sequentially in one MATLAB session. Four separate sessions can each run a different part for faster local generation. Completed chunks are checked and reused. A changed configuration or mismatched checksum is rejected rather than silently overwriting data. Partial saves use temporary filenames and are moved into place only after an exact save/reload check.

The root `validation_report.json` records verified counts, unique initial-state count, empirical noise statistics, source/hash checks, and per-time training summaries. Validation reads every saved chunk and verifies finite values, array shapes, initial bounds, time-zero inclusion, seed/split/config identities, hashes, and the aggregate noise scale. A malformed or incomplete dataset does not receive a completed root manifest.

## Read the data

```matlab
folder = fullfile('data','generated','hover_exp1_v1');
manifest = jsondecode(fileread(fullfile(folder,'manifest.json')));
trainingChunks = manifest.chunks(strcmp({manifest.chunks.split},'train'));
loaded = load(fullfile(folder,trainingChunks(1).file),'samples');
s = loaded.samples;
X = s.initial_states;                      % 12 x trajectories
Y = s.states(:,2:end,:);                   % 12 x 100 x trajectories
Y_flat = reshape(Y,1200,[]);               % State-major within each time
% s.states includes time zero: 12 x 101 x trajectories.
% s.controls: 3 x 100 x trajectories.
% s.derivative_noise: 12 x 100 x trajectories.
```

Keep calibration chunks separate when fitting surrogates, residual PCA, or scale factors. Reserve a new independently seeded evaluation dataset for final coverage assessment. The training plot and empirical ranges are descriptive statistics, not probabilistic reachability bounds.
