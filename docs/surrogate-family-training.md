# Full surrogate-family training

Completed November 2, 2026: all 100 networks are selected, refitted, and MATLAB-verified in `output/training/hover_family_v2/`. The implementation selects and refits one 12→24→12 ReLU network for every future time 0.05, 0.10, …, 5.00 seconds. Every network maps the original initial state directly to its future state. This is the training stage of the reproduction, using the explicitly assumed [2024 loss adaptation](surrogate-training-protocol.md).

Subsequent stage: [training-residual PCA geometry](pca-residual-geometry.md) has also been fitted and independently verified. The training-stage results below remain the record of model selection and refitting.

## Fixed selection and refit protocol

`configs/hover_surrogate_family.json` records the frozen procedure and numerical settings:

1. Use seed 20261102 to split the original 42,000 training trajectories into 37,800 fitting and 4,200 validation examples. Reuse the exact same indices for every segment.
2. Initialize each development network and its q/alpha from a reset seed 20261102. Use the existing 200-epoch budget, Adam learning rate 0.001, batch size 600, float64 CPU execution, q initialized at 0.001, alpha initialized to inverse fitting-output SD, quantile 0.9999, and pinball penalty 1e6. The loss remains a batch sum plus one width term.
3. Select the earliest epoch with the lowest validation normalized RMSE, considering epochs 0 through 200. For each state coordinate, divide errors by its fixed development-fitting output SD, then take the square root of the mean squared normalized error across all validation examples and coordinates. Epoch zero is included explicitly; if it wins, the model is reported as untrained rather than silently assigned a later epoch. Continue recording the empirical 0.9999 quantile of coordinate-max normalized absolute error as a diagnostic, not the selection criterion.
4. Reset the seed and initialize a fresh network, q, and alpha. Recompute input/output normalization from all 42,000 training examples. Train for exactly the selected number of epochs on all 42,000. Retain the final fixed-duration weights. Do not choose another checkpoint from refit errors.
5. Fold both affine normalizations into the exported physical-coordinate weights. Save q/alpha, physical weights, normalization-containing PyTorch checkpoint, fitting diagnostics, prediction fixtures, stage metadata, and source hashes.

The same seed across segments matches the pilot experiments; these remain separate optimizations with different targets. Each full-data refit epoch contains 70 batches versus 63 during development selection. Thus the refit keeps the selected number of data passes and performs approximately 11.1% more optimizer updates per epoch. This transfer rule is a documented reconstruction choice, not a recovered PCA-DDReach author setting.

The validation scores describe the development checkpoints. Once validation examples enter the full-data refit, they no longer provide an independent validation estimate for the final networks. Refit fitting RMSE is labeled as such. Later coverage/generalization assessment requires the reserved calibration and new evaluation data. The entire training pipeline excludes calibration trajectories.

## Execution and resumption

From the repository root, using the pinned local Python environment:

```sh
.venv/bin/python -m pytest python/test_surrogate.py python/test_family_training.py -q
.venv/bin/python python/train_family.py --workers 4
```

The default output is `output/training/hover_family_v2/`. `--steps 1 50 100` executes a subset under the same immutable family configuration. A later invocation without `--steps` fills the remaining models. Worker count affects execution only; it does not change model seeds or the method. The CLI sets one numerical-library thread per worker to limit oversubscription.

The loader verifies training-chunk hashes and loads all future states once in the parent process. Spawned workers receive copies in memory. Only manifest records marked `train` are opened. Calibration paths are neither opened nor inspected.

Resumption occurs at completed model boundaries, after both selection and refit. Every segment is written into a private staging directory. The final directory is published by rename only after a completion record containing artifact hashes is written. Interrupted staging directories do not count as completed models. A root file lock prevents two live coordinators from sharing one output directory. Changed configuration, implementation, dependencies, saved splits, or completed model bytes are rejected. An interrupted in-progress model is recomputed, not resumed from an optimizer checkpoint. No existing development experiment is overwritten.

The root manifest is updated atomically as models finish. Its status becomes `complete` only after all 100 segment directories have been committed. Rerunning verifies every committed artifact before skipping it. Calibration access remains false in the configuration, per-model records, and manifest.

## Files

```text
output/training/hover_family_v2/
  config.json                   # Frozen method, source/data hashes, versions
  source/                       # Matching implementation/config snapshots
  split_indices.npz             # Development fit/validation and full-refit indices
  training_files.json           # Only the 44 training chunks
  manifest.json                 # Status and all final model hashes
  segments/001/ ... segments/100/
    selection/history.json      # Scores and learned loss parameters each epoch
    selection/checkpoint.pt     # Selected development checkpoint
    selection/surrogate.mat
    refit/history.json          # Fixed-duration fitting diagnostics
    refit/checkpoint.pt          # Final model including normalization buffers
    refit/surrogate.mat          # Physical weights and prediction fixtures
    result.json                 # Epoch choice, sample counts, metrics, timing
    complete.json               # Source fingerprint and artifact hashes
```

The learned loss alpha values are not the PCA-coordinate scales needed later. PCA residual fitting has its own training-only geometry and is a subsequent stage.

## Selection-policy revision from training/validation evidence

The initial `hover_family_v1` run used the extreme-tail validation score alone to choose checkpoints. It completed all 100 model pairs, but seven segments selected epoch zero: steps 8, 12, 36, 37, 39, 41, and 52. Many other segments stopped after only a few epochs. Inspecting per-state validation errors showed that this criterion could prefer an untrained or underfit network because a few stochastic coordinates dominate the near-maximum statistic.

For example, at 0.4 seconds, the tail-selected epoch-zero model had x/y validation RMSE approximately 0.121/0.122. Epoch 51 on the same optimization trajectory had x/y RMSE approximately 0.00974/0.00901 and normalized aggregate RMSE 0.712 rather than 1.010. This is training/validation evidence for revising checkpoint selection; no calibration samples were inspected.

The replacement run `hover_family_v2` uses validation normalized RMSE to select duration. The actual quantile-plus-width training loss, initialization, optimizer, split, and 200-epoch search budget remain unchanged. Both runs retain their own matching source/config snapshots. The first run is retained as a diagnostic and must not be used as the final surrogate family. This selection rule is another explicit reconstruction choice because the PCA paper's training recipe was not recovered.

## Validation

Seven Python tests cover the numeric loss/gradients, affine export equivalence, checksum-verified future-state loading with calibration exclusion, full-data refit/sample counts and selected duration, resumption/configuration/corruption rejection, serial/parallel model equality, and the checkpoint-selection regression with a noisy tail statistic and tied normalized RMSE. The full-data-refit test executes real optimization on a small synthetic training-only dataset; its calibration filename deliberately does not exist.

Before the initial tail-selected run, steps 1, 50, and 100 were independently recomputed with the family pipeline. Their selected epochs, scores, weights, q, and alpha matched the earlier development experiments bit for bit. Their full-data refits used all 42,000 samples. This tested continuity with the established optimization recipe and exercised actual run resumption when expanding to the other 97 models. The replacement family uses the revised checkpoint criterion described above.

Verify all 100 finished models' fixtures in MATLAB:

```matlab
addpath('matlab');
report = verify_surrogate_family;
```

The verifier requires a complete 100-segment manifest, validates final-model hashes, confirms all exports used 42,000 samples and their selected epoch count, checks architecture and finite/positive parameters, and compares all 256 prediction fixtures per model to PyTorch. Its root report is `matlab_export_validation.json`. This numerical export check complements the existing [NNV backend checks](endpoint-training-and-nnv-smoke.md).

## Completed results

- 100/100 final models, each refitted on all 42,000 training examples.
- Selected duration: 44–57 epochs, median 50. No epoch-zero checkpoints remain.
- All 100 development checkpoints improve normalized validation RMSE over the constant fitting-mean predictor: improvements range from 16.69% to 33.04%, median 22.17%.
- MATLAB forward evaluation matches PyTorch within 6.67e-16 across 25,600 saved input fixtures. All exported architectures, sample counts, epoch counts, finite weights, and positive loss parameters pass.
- A real resume invocation verified every committed artifact and skipped all 100 completed models.
- An independent chunk-wise audit opened exactly the 44 training chunks, verified their hashes, checked all full-refit indices, compared every refit normalization mean against all 42,000 trajectories, and reconstructed every MAT layer from its safe-loaded checkpoint. Maximum mean disagreement from summation order was 1.56e-14, within the audit's 1e-12 tolerance.
- For every segment, all 201 development epochs' tail scores and per-state RMSE values match the initial run bit for bit. This verifies that the revision changes the chosen checkpoint and refit duration without changing the optimization trajectory or loss.
- Calibration trajectories remain unopened, and PCA geometry and final evaluation have not been fitted/run.

| Prediction time | Selected epoch | Development normalized RMSE | Improvement over constant mean | Development x/y RMSE |
| --- | --- | --- | --- | --- |
| 0.05 seconds | 46 | 0.66859 | 33.04% | 0.00855 / 0.00770 |
| 0.40 seconds | 51 | 0.71248 | 29.00% | 0.00974 / 0.00901 |
| 2.50 seconds | 50 | 0.78111 | 22.02% | 0.04460 / 0.04497 |
| 5.00 seconds | 50 | 0.82921 | 16.82% | 0.13142 / 0.13498 |

These are development-checkpoint metrics, not independent performance estimates for the final full-data refits. The initial tail-selected family's smaller tail scores at some times do not contradict the revised family's better aggregate RMSE: checkpoint selection optimizes a different diagnostic, while the training objective is unchanged. No nominal coverage or exact paper-result agreement is established by these training metrics.

Additional artifacts in the final family folder:

```text
summary.json                       # Aggregate training/development metrics
training_summary.png               # Validation RMSE and epoch counts vs time
matlab_export_validation.json       # All 100 MATLAB export checks
audit_refits.py                     # Saved independent audit procedure
independent_audit.json              # Data/normalization/checkpoint audit results
```

Regenerate the summary with `.venv/bin/python python/plot_family_training.py`. The sum of per-model selection/refit elapsed times is approximately 818 seconds; execution used four CPU workers, so this sum is not the overall wall-clock duration. The method is locally tractable on the M1 Max. The next stage is training-only residual PCA fitting followed by separately frozen-score calibration.
