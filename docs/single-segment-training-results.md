# First surrogate training experiment

Completed November 2, 2026. This is a development experiment for the state at 2.5 seconds (step 50), not a full 100-network reproduction or a reachability certificate.

## Data and objective

Loaded only the 44 training chunks from the validated dataset. A deterministic seed-20261102 split uses 37,800 trajectories for fitting and 4,200 for validation. No calibration trajectories were loaded. These validation samples are part of the original 42,000 training pool; a final refit on all 42,000 and separate evaluation data remain future steps.

The model is a 12→24→12 network with ReLU hidden activation and a linear output. Training uses the assumed 2024 per-segment quantile-plus-width loss, with learned positive alpha and nonnegative q. Alpha is parameterized by exp and q by softplus. Output and input scaling use the fitting subset only; fixed input coordinates use scale one. The loss is evaluated after mapping predictions back to physical state units. No MSE warm-up is used.

Optimization uses Adam, learning rate 0.001, batch size 600, 200 epochs, float64 on the local CPU, quantile 0.9999, and penalty 1e6. Initial alpha is inverse fitting-output standard deviation. The selection metric is the empirical 0.9999 validation quantile of the maximum absolute error across 12 coordinates, normalized by fixed fitting-output standard deviations. It is a diagnostic statistic, not a finite-sample coverage claim.

## Runs and result

Both trials use the same data split and initial network seed. The first trial initializes q from the initial fitting-error quantile (approximately 4.365). It did not beat a constant fitting-mean predictor on the selected validation metric. Its outputs are retained under `output/training/segment_050_seed_20261102/`.

The second trial initializes q at 0.001, using the magnitude from the older author's code while allowing q to learn as specified by the paper. This changes initialization, not the objective or the independent-segment assumption. It produces the useful development checkpoint under `output/training/segment_050_seed_20261102_q0.001/`.

| Metric | Constant fitting-mean predictor | Selected surrogate |
| --- | --- | --- |
| Validation normalized max-error quantile | 4.12580 | 3.90702 |
| Position x validation RMSE | 0.31335 | 0.07327 |
| Position y validation RMSE | 0.31718 | 0.06333 |

The selected checkpoint is epoch 195. The max-error metric improves by approximately 5.30% over the constant predictor. Small noisy state components limit this metric, so inspect the saved per-state errors as well. Training-loop runtime was approximately 6.64 seconds, excluding data loading and plotting. The learning curve is still improving near the run's end; these settings are not established as optimal.

## Artifacts and checks

- `config.json`: settings, dependency versions, source hashes, dataset manifest hash, and training-file list.
- `split_indices.npz`: exact fitting/validation indices.
- `history.json`: validation scores/errors, q, alpha, width proxy, and fixed-fitting-batch objective/pinball terms.
- `checkpoint.pt`: selected PyTorch state; safe weights-only reload was checked.
- `surrogate.mat`: physical-coordinate W1, b1, W2, b2, learned q/alpha, and prediction fixtures.
- `matlab_export_validation.json`: MATLAB forward evaluation agrees with PyTorch within 3.33e-16 over 256 inputs.
- `source/`: copies of the implementation and decision config matching the recorded source hashes.
- `result.json` and `learning_curve.png`: summary and selected validation curve.

Affine normalization is folded into the exported layers, so MATLAB receives the same 12→24→12 ReLU function without an external preprocessing step. This export check establishes numerical interoperability; NNV reachability has not been run.

Three Python tests pass: hand-calculated loss and gradients; correct future-time loading with calibration exclusion and checksum rejection; and preservation of physical predictions under affine export. The earlier 14 MATLAB tests cover simulation/data generation and the numeric reference loss. The export is also checked by an actual MATLAB execution.

## Commands

Use the isolated Python 3.12 environment, with versions recorded in `requirements-training.lock.txt`. From the repository root:

```sh
.venv/bin/python -m pytest python/test_surrogate.py -q
.venv/bin/python python/train_segment.py --step 50 --epochs 200 --seed 20261102 --initial-q 0.001
```

The trainer refuses to overwrite an existing experiment directory. The exact run above is already present. Keep it or archive it explicitly before rerunning; changing the seed creates a different fitting/validation split and is a separate experiment.

In MATLAB:

```matlab
addpath('matlab');
verify_surrogate_export('output/training/segment_050_seed_20261102_q0.001/surrogate.mat');
```

Next, verify that the training recipe works at early and late times and run an NNV smoke test on these exported weights. Then finalize settings and fit/refit the complete surrogate family. Keep the 20,000 calibration trajectories reserved until those choices are frozen.
