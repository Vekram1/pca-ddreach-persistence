# PCA-DDReach source and artifact audit

Checked 2026-10-30. This document records source inspection, with the subsequent controller verification noted below. A small local simulation pilot is now documented in [the data README](../data/README.md); it is not a completed reproduction of a paper experiment.

## Paper identity and method

The target is **PCA-DDReach: Efficient Statistical Reachability Analysis of Stochastic Dynamical Systems via Principal Component Analysis**, Navid Hashemi, Lars Lindemann, and Jyotirmoy V. Deshmukh, NeuS 2025, PMLR 288:693–707. [Publisher record](https://proceedings.mlr.press/v288/hashemi25a.html), [conference PDF](https://neus-2025.github.io/files/papers/paper_93.pdf), [arXiv v1](https://arxiv.org/html/2505.14935v1).

The method combines independent initial-state-to-segment ReLU predictors, NNV surrogate reachability, training-residual PCA, and separate robust conformal calibration. PCA rotates and recenters errors; it is not principally a dimensionality truncation. One maximum score covers all trajectory coordinates. Experiments concern hovering and goal-reaching quadcopters and a 27D hybrid powertrain. [Paper, sections 2–4](https://arxiv.org/html/2505.14935v1).

## What was actually inspected

### Older author artifact: DDReach

The author's [homepage](https://navidhashemicontrol.github.io/collection-archive/) lists DDReach. The public repository is [Navidhashemicodes/DDReach](https://github.com/Navidhashemicodes/DDReach). Its inspected default-branch commit is `ad22edbfda50774355af2b46503791709478dce1`; repository metadata reports the last push on 2024-12-11, before the PCA paper. This is supporting baseline material, not a verified PCA-DDReach artifact. [Repository metadata](https://api.github.com/repos/Navidhashemicodes/DDReach).

The complete recursive tree was inspected (`truncated: false`). It contains MATLAB examples, Python training scripts, `.mat` controllers/models, and saved outputs. It contains no path named PCA and no LICENSE file. GitHub reports `license: null`. These observations establish what this repository exposes; they do not establish that PCA code is unavailable elsewhere. [Pinned tree](https://api.github.com/repos/Navidhashemicodes/DDReach/git/trees/ad22edbfda50774355af2b46503791709478dce1?recursive=1).

The [README](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/README.md) asks for NNV, MOSEK with an academic license, and CORA. It does not pin package versions or provide a single automated reproduction command.

The inspected [quad training script](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Lip_bound_trainer_MSE_traj/train_quadMSE.py) imports PyTorch, torchvision, NumPy, SciPy, matplotlib, and hdf5storage. It loads external training data and uses hardcoded Windows paths for initialization weights. These imports describe the old script, not minimum dependencies for a new implementation.

The quad example folder contains `Control.mat` and `quad_controller_3_64`; their subsequent local verification is described below. Its [data-generator entry point](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/main_data_generator_Quad.m) sets the first six initial coordinates uniformly within ±0.2 and fixes the remaining six to zero; it uses a 0.1-second step, horizon 50, and a hardcoded Windows source path. The [trajectory generator](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/Quad_12_nln_Datagenerator_ss.m) evaluates the controller once per step and holds sampled noise inside the ODE integration. Its [dynamics](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/Quad_12.m) adds noise to derivatives. A post-step additive-noise implementation would differ.

Subsequent local verification on the same date loaded `Control.mat` in MATLAB and compared all weights, biases, activations, and sample predictions with the text controller parsed by the upstream reader. All comparisons passed with numeric tolerance `1e-12`. The eight downloaded artifacts also match their upstream Git blob identities. [Tests](../tests/test_generate_hover_samples.m), [provenance](../third_party/ddreach/PROVENANCE.md).

Follow-up reading of [Hashemi et al. (2024b), Section V](https://arxiv.org/abs/2407.11609) explains a coarse 0.1-second, 50-step surrogate-training grid with analytical expansion to the original 0.05-second, 100-step grid. Thus the 50-step artifact is not, by itself, evidence of an unrelated benchmark. Controller/noise update timing still needs reconciliation: generating trajectories at the coarse interval need not reproduce subsampling of trajectories generated at the fine interval. See [2024 quadcopter reference notes](quadcopter-2024-reference-notes.md) for the inherited setup and remaining source conflicts.

The DDReach folder called `power-train` is a **five-state fuel-control Simulink example**, as shown by `n=5` and the `AbstractFuelControl_M2_Navid.slx` call in its [generator](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/power-train/PT_nln_Datagenerator_ss.m). It must not be substituted for the target paper's 27D benchmark.

### Candidate goal-reaching controller material

The author's [STL_dropout tree](https://api.github.com/repos/Navidhashemicodes/STL_dropout/git/trees/2810237aeadcf83cabb2a300019800a8aae3449b?recursive=1) contains a 12D quad example, `Good_results_submitted.mat`, controller conversion functions, and dynamics. The inspected [plotting script](https://github.com/Navidhashemicodes/STL_dropout/blob/2810237aeadcf83cabb2a300019800a8aae3449b/MATLAB_known_model/Dyn_pro_Criticaltime_waypoint_SaferesmoothingTotalSTL2LB_dp_taliro/Test/12_dim_Quad_submitted_init_uncertainty/Result_plotter.m) reconstructs a tanh controller from stored parameters and feeds it state plus time. This is a plausible lead, not confirmation that the checkpoint matches the PCA experiment. Binary checkpoint contents were not loaded.

### CORA powertrain family

The official [CORA powertrain example](https://github.com/TUMcps/CORA/blob/904a4442e68b1dc149a34e917dd63a7d3fb49a3a/examples/hybridDynamics/hybridAutomaton/example_hybrid_reach_02_powerTrain.m) cites Althoff and Krogh's benchmark. It runs a three-location hybrid model with a 0.0005-second reachability step, changes acceleration input at 0.2 seconds, and ends at 2 seconds.

However, the inspected [initializer](https://github.com/TUMcps/CORA/blob/904a4442e68b1dc149a34e917dd63a7d3fb49a3a/models/Cora/powertrain/initPowerTrain.m) supports dimensions `7, 9, 11, 13, 15, 17, 21, 31, 41, 51, 61, 101`, not 27. It constructs symbolic Jacobians and hybrid guards/resets. Thus the public model family is available, but the precise 27D variant still needs recovery or documented adaptation. [Parameters](https://github.com/TUMcps/CORA/blob/904a4442e68b1dc149a34e917dd63a7d3fb49a3a/models/Cora/powertrain/powertrainParameters.m) supply physical constants and initial-set generators.

### NNV

The [current official NNV README](https://github.com/verivital/nnv/blob/master/README.md) identifies it as a MATLAB toolbox with star reachability and lists MATLAB/toolbox requirements. Current NNV 3.0 instructions are newer than the PCA paper; do not assume those versions reproduce the authors' environment. A minimal ReLU-star smoke test should establish the actual required subset and solver before full installation.

## Remaining evidence gaps and recommended gates

- **Exact artifact:** Searches for the exact paper name and the author's public repository list did not identify a dedicated PCA-DDReach release. This is a bounded search result, not proof of nonexistence. Request or locate scripts, seeds, checkpoints, and figure generation files before promising exact numerical reproduction.
- **License:** No DDReach license was found. Establish intended source reuse terms before redistributing its code; an independent implementation can use it as inspected reference material.
- **Simulator fidelity:** Verify the two controller checkpoints, coordinate conventions, initial-state sets, integration solver/tolerances, and noise placement. Record differences explicitly.
- **Powertrain:** Recover the 27D equations and stochastic hybrid transition semantics. A similarly named fuel-control example does not satisfy this gate.
- **Dependencies:** Confirm MATLAB and necessary toolboxes/solvers are accessible, or budget a separate sound star-reachability implementation and validation effort. Python trajectory sampling alone cannot replace a sound surrogate reachability backend.
- **Reproduction claim:** Treat matching the method and qualitative conservatism trend as a first milestone. Treat matching all plots and runtime entries as a later milestone contingent on resolving the inputs above.

Feasibility assessment (inference): the statistical core appears implementable from the mathematical description. Exact benchmark reproduction remains conditional on simulator/controller recovery and a working sound reachability backend. The most useful first experiment is one small quad model evaluated through the complete simulation → training → calibration → star reachability → inflation path.
