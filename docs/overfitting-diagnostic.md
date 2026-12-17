# Noise memorization concern: retrospective diagnostic

Checked December 1, 2026. No predictors, geometry, thresholds or existing results
were changed. This is a diagnostic of the frozen hovering reconstruction, not
an additional training experiment or evidence about the authors' checkpoints.

## Question

Unique initial states can act as identifiers for noisy training outcomes. An
expressive predictor could memorize those outcomes, yielding optimistic
training residual geometry and expensive subsequent conformal inflation.
Independent calibration protects marginal coverage under its assumptions; it
does not guarantee an efficient geometry.

## Existing mitigation and its limits

The saved [training protocol](surrogate-family-training.md) uses 37,800 fitting
and 4,200 validation trajectories to select each development model's training
duration by normalized validation RMSE. The final 100 networks each have one
24-neuron hidden layer and are refitted on all 42,000 training trajectories for
the selected duration (44–57 epochs). After refitting, the old validation
examples are training examples; their development metrics are not independent
estimates for the final models. The 20,000 calibration trajectories were
excluded from predictor fitting and selection. No capacity sweep or comparison
of in-sample versus held-out PCA fitting was performed.

## Direct check on the final models

Loaded the 100 final `refit/surrogate.mat` exports listed in
`output/training/hover_family_v2/manifest.json`; verified all their recorded
SHA-256 hashes. Read all 20,000 original calibration trajectories from
`data/generated/hover_exp1_v1/manifest.json` using `ddreach_baseline.read_chunk`,
which verifies chunk hashes. Evaluated each final network on each calibration
initial state and accumulated residual moments separately for every time and
state. Training RMSE came from each final model's saved
`refit_fitting_rmse`, independently checked against
`sqrt(diag(training_covariance) + training_mean**2)` in the PCA artifact.

For each of 100 times and 12 state components, formed calibration RMSE divided
by training RMSE. These 1,200 entries are descriptive coordinates, not independent
statistical replications.

| Diagnostic across 1,200 entries | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: |
| Calibration / training raw prediction RMSE | 0.985440 | 1.002117 | 1.018642 |
| Calibration / training residual SD along frozen training PCA directions | 0.983217 | 1.001617 | 1.019856 |

For the second row, transformed calibration residuals using the saved training
mean and basis, estimated calibration covariance about its own empirical mean,
and compared its diagonal to `V.T @ training_covariance @ V`.

This checks marginal second moments in the fixed PCA directions, not equality
of full covariance, tail dependence or PCA eigenvectors.

## Interpretation

There is no large training-to-independent-calibration error gap in these final
models. Severe training-noise memorization with substantially larger fresh
prediction errors is not supported by this diagnostic. This does not prove
the absence of all overfitting or establish that training-fitted PCA is optimal,
especially for the extreme whole-trajectory tail used at 99.99% coverage.

A separate controlled experiment would be needed to attribute conservatism
to predictor capacity or in-sample PCA fitting: vary capacity with validation,
or fit geometry on independent predictor-held-out data, while preserving
an independent calibration set and accounting for data budgets.
