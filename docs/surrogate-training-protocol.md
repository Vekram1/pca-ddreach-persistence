# Surrogate-training loss decision

Selected on November 2, 2026 by the user: use the **2024 quantile-plus-width objective** for PCA-DDReach training as an explicit reproduction assumption. The [source search](pca-ddreach-training-loss-search.md) remains valid: the exact PCA paper loss was not recovered. This decision allows implementation to proceed without treating an unknown author setting as confirmed.

## Adaptation to the segmented models

Train 100 independent networks, each mapping the original 12D initial state to the 12D state at one future time. Each has architecture `[12,24,12]`, ReLU hidden activation, and a linear output. For segment k, use its own positive scale vector alpha_k and nonnegative scalar q_k, both learned with the network weights.

For sample i and coordinate j, define errors in physical state units, then compute:

```text
R_ik = max_j alpha_kj * abs(target_ikj - prediction_ikj)
L1_k = sum_i [delta_bar * max(R_ik - q_k, 0)
             + (1 - delta_bar) * max(q_k - R_ik, 0)]
L2_k = q_k * sum_j (1 / alpha_kj)
L_k  = c * L1_k + L2_k
```

This follows [2024 Section 3, Equations 3.2–3.6](https://arxiv.org/html/2407.11609v1#S3) within each segment. Applying it independently per segment is our additional adaptation: the original objective uses a maximum over an entire trajectory. A single shared maximum would couple the segment networks during optimization. We retain independent segment training and record the distinction.

Follow the paper's trainable q rather than the older author script's fixed q=0.001. Initial proposed numerical settings are delta_bar=0.9999 and c=1e6, taking values from the inspected older training script. They are provisional training settings, not recovered PCA-DDReach hyperparameters. The batch loss uses a sum, with the width term applied once, so changing batch size changes the balance of the terms and must be recorded. Do not silently replace the sum with a mean.

`configs/hover_surrogate_training.json` records the decision. `matlab/quantile_surrogate_loss.m` is the numeric reference evaluator. The differentiable PyTorch objective, loader, and model export are in `python/surrogate.py`, with the first development training loop in `python/train_segment.py`. [The first run](single-segment-training-results.md) documents optimization settings, initialization sensitivity, validation, and MATLAB verification.

## Separation from calibration

Use training data only for fitting network weights, q, alpha, output transformations, and later PCA residual geometry. Keep the 20,000 calibration trajectories untouched during training and model selection. Training-loss alpha values do not replace PCA-DDReach's training-fitted PCA-coordinate scales. Subsequent conformal calibration still reduces every complete trajectory to one maximum score across all segments and coordinates; independently trained segment losses do not establish trajectory-level coverage by themselves.

All [100 final surrogate refits](surrogate-family-training.md) are complete in `output/training/hover_family_v2/`, with MATLAB-verified exports. Duration is selected by validation normalized RMSE on the fixed 37,800/4,200 split; each fresh refit uses all 42,000 training trajectories for its selected epoch count. The initial extreme-tail-only criterion selected untrained checkpoints for seven models and is retained only as a diagnostic in `hover_family_v1`. This revision changes checkpoint selection, not the quantile-plus-width training loss. [Endpoint and NNV checks](endpoint-training-and-nnv-smoke.md) establish working no-LP and LP-backed star paths following installation of Optimization Toolbox. [Training-residual PCA geometry](pca-residual-geometry.md) is now fitted and independently verified, using all directions and training-max omega scales from the PCA paper. Calibration remains reserved.
