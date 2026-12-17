# Executable 2024 hovering baseline audit

Follow-up, November 4: the [completed reconstructed experiment](hover-experiment1-results.md) now includes the full 2024 author-checkpoint comparison, exact output bounds and 30,000 independent evaluation trajectories. The notes below describe the earlier milestone.

Investigated November 4, 2026. This note concerns the 2024 DDReach comparison used
by PCA-DDReach Experiment 1, not the current same-surrogate axis-error ablation.
No production code or fitted local model was changed during this audit.

## Available author checkpoint

The pinned author repository contains a usable frozen monolithic surrogate:

- Repository: [Navidhashemicodes/DDReach](https://github.com/Navidhashemicodes/DDReach).
- Revision: `ad22edbfda50774355af2b46503791709478dce1`.
- Directory: `Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/`.
- [Main_network_Quad_stochasticsystem.mat](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/Main_network_Quad_stochasticsystem.mat): 2,589,720 bytes.
- [Alpha_params_Quad_stochasticsystem.mat](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/Alpha_params_Quad_stochasticsystem.mat): 5,000 bytes.

The complete recursive tree has 476 entries and is not truncated. No standalone
no-shift reachset MAT is present: the driver saves `GGG.mat`, but that file is not
in the tree. A 144,573-byte `result.fig` is present; it is a saved plotting artifact,
not a substitute for recomputing calibrated reachable sets on the local benchmark.

Downloaded files are under `output/reference/baseline_audit/`. Every downloaded
file was checked against its pinned Git blob SHA-1. `manifest.json` records paths,
byte sizes, Git blob IDs and SHA-256 digests. The saved model can avoid retraining,
with the comparison explicitly described as reuse of the author's checkpoint.

SciPy inspection of the MAT payload establishes:

```
net.dims = [12, 200, 400, 600]
net.weights = [(200,12), (400,200), (600,400)]
net.biases = [(200,), (400,), (600,)]
net.activation = 'relu'
net.name = 'Main_network_Quad_stochasticsystem'
alpha_values.shape = (600,)
alpha_values range = [0.006410707664830302, 0.07791235378705928]
```

There is no normalization metadata or preprocessing operation in the driver's
forward path. The floating-point weights are stored as doubles but agree with
float32 values. This checkpoint resolves the ambiguous 20-versus-200 first hidden
width in favor of 200 for this artifact. It does not establish exactly which
checkpoint produced the 2025 paper's red curves.

## Coarse-to-fine expansion: recoverable interior, unknown first boundary

The [2024 paper, Section 5](https://arxiv.org/html/2407.11609v1#S5) describes training
on every second recorded future sample and expanding 600 outputs to 1200 through
a final linear map. The corresponding author driver has `horizon=50`, creates no
interpolation matrix, and plots a coarse grid. Therefore it cannot establish the
first missing sample's interpolation convention.

For coarse predictions `z_k = F_k(x0)` at time `0.1*k`, the interior convention is
straightforward: fine even steps copy `z_k`, and fine odd steps between anchors
average the neighboring coarse predictions. The first fine step, at 0.05 seconds,
needs an explicit decision:

- Interpolate between the known initial state and `z_1`: `(x0 + z_1)/2`.
  This is physically natural and exactly representable if the input is carried
  through as a linear skip path. It cannot be represented by a constant
  `1200 x 600` output-only matrix for an arbitrary trained surrogate.
- Use an output-only boundary rule, such as extrapolation from the first two
  coarse predictions. No inspected author source specifies such a rule.

Consequently a new implementation must record its first-boundary choice as an
assumption. Do not silently label an inferred boundary rule as the author's exact
implementation. Interior linear interpolation is independent of this ambiguity.

The inherited simulator also uses a 0.1-second control/noise redraw interval in its
released data generator; the current reconstruction redraws at 0.05 seconds. Reuse
of this checkpoint on local trajectories is valid as a fixed predictor followed
by separate calibration, but it is a benchmark reconstruction, not identical
training provenance.

## LP scaling update and a concrete script problem

The author's [Add_LP.m](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/src/conf_bound/Add_LP.m)
sets `omega = 1/alpha`, computes componentwise absolute prediction errors `E_ij`,
and scores `R_i = max_j(E_ij / omega_j)`. Its LP has independent constraints
`omega'_j >= E_ij/R_i` and minimizes a positive scalar times `sum_j omega'_j`.
It can therefore be solved without a large dense constraint matrix:

```
omega'_j = max_i E_ij/R_i
```

This is also the analytic solution printed immediately after the
[paper's Equation (4.3)](https://arxiv.org/html/2407.11609v1#S4). If a trajectory has
score zero, every component error is zero and its constraint is vacuous; handle
that explicitly instead of forming `0/0`. For strictly positive initial scales,
the update never increases a scale and preserves each LP trajectory's maximum
score: an initially active coordinate forces equality at that trajectory's score.

Important execution conflict: the paper reports 2,000 LP trajectories, whereas the
no-shift driver requests 11,000. `Add_LP.m` also tries to compute `q_init` using
`floor((L+1)*delta)+1`; at `delta=0.9999` and L=2,000, it requests rank 2,001 and
throws an error. That quantile multiplies the entire objective by the same scalar
and has no effect on its optimizer. The analytic Equation (4.3) can use 2,000
separate LP trajectories without that unnecessary preliminary quantile. This is
a justified implementation of the stated optimization, not a literal rerun of
the buggy driver.

The paper says scales are interpolated before the LP. Which quantity it calls
the interpolated scale is ambiguous against the release's `alpha_values` and
`inv_Coefficients` names. Document the implementation as interpolation of positive
`omega=1/alpha` before updating full-grid scales; do not describe this inference as
verified author behavior. No missing fine sample should be ignored by calibration.

## Reachability and calibration recipe

The [no-shift driver](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/Test_max_pysinglemodel_nodist.m)
uses two intervals for each of the six nonconstant initial coordinates, producing
64 boxes. It uses approximate-star propagation through two hidden ReLU layers.
The saved model can be propagated on its 600-dimensional output and then linearly
expanded, provided dependencies of any initial-state skip path are retained.

A practical complete comparison is:

1. Freeze the author checkpoint and its 600 learned scales with hashes.
2. Specify the fine-grid predictor, first-boundary rule, and scale interpolation.
3. Use 2,000 training-pool trajectories reserved for LP fitting, separate from all
   20,000 calibration trajectories. Since the author checkpoint is reused rather
   than refitted, explicitly report its unknown original training examples and
   runtime provenance instead of claiming a new 40,000-trajectory training run.
4. Compute full-grid absolute errors and the analytic scale update above.
5. Freeze those full-grid scales. Compute one maximum normalized error per reserved
   calibration trajectory. At the current no-shift/0.9999 target and 20,000 samples,
   the paper's robust rule and the released ordinary rank both select rank 20,000.
6. Propagate the 64 initial boxes using NNV approximate-star, add the calibrated
   physical error box with independent predicates, and project the union.
7. Evaluate this fixed method on the same fresh trajectories used for PCA-DDReach.
   Keep error-score coverage and full star membership distinct from projection
   containment. Preserve all assumptions in Figure 3-style comparisons.

NNV's approximate-star output predicates are numerous, but the 600 output rows do
not themselves add nonlinear predicates. Computing 1,200 output extrema for each
of 64 cells can dominate runtime. Since error boxes are fixed across partitions,
coordinate extrema may be taken over the union before adding error supports.
This produces exact coordinate projections of that union; it does not replace
the union's full joint geometry.

## Training provenance if a new baseline is required

The [train_quad.py](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Lip_bounded_trainer_traj_qreg_independent/train_quad.py)
script builds the saved architecture and selects 40,200 examples. It initializes
from separate MAT files, uses float32, Adam 0.001, batch 600, 200 epochs, fixed
q=0.001 and penalty 1e6. Its [trainer.py](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Lip_bounded_trainer_traj_qreg_independent/trainer.py)
learns exponentiated scale parameters, uses a batch **mean** pinball term, and
rescales each weight matrix if its spectral norm exceeds 100. Those details differ
from the local segmented adaptation, so reusing the local training function would
not automatically reproduce this author baseline. The saved runtime MAT contains
the string `2 hours `, which is historical metadata, not a local benchmark.

The saved data-description MAT contains the string ` Train with artificial noise,
test with no artificial noise`. It is not a structured dataset specification and
conflicts with the stochastic no-shift narrative; do not use that text to change
the current frozen simulator or silently claim exact checkpoint-data identity.
