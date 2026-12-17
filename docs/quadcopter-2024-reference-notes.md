# Hovering quadcopter: 2024 reference notes

Checked 2026-10-30. This note records the inherited source requirements. A local 100-trajectory pilot and controller consistency checks were subsequently completed; see [the data README](../data/README.md). No surrogate training or full experiment reproduction has been executed.

## Citation map

PCA-DDReach Appendix A.1 points to **Experiment 2** of Hashemi, Lindemann, and Deshmukh, *Statistical Reachability Analysis of Stochastic Cyber-Physical Systems Under Distribution Shift* (2024b). Appendix A.2 instead points to the distinct 2024a controller work for goal reaching. [PCA Appendix A](https://arxiv.org/html/2505.14935v1#A1).

Primary copies: [TCAD final, NSF PDF](https://par.nsf.gov/servlets/purl/10560402), DOI [10.1109/TCAD.2024.3438072](https://doi.org/10.1109/TCAD.2024.3438072); [arXiv v1 HTML](https://arxiv.org/html/2407.11609v1), [arXiv PDF](https://arxiv.org/pdf/2407.11609). Final printed pages 4257–4259 correspond to arXiv PDF pages 15–18. Final Fig. 2 contains the dynamics; arXiv labels them Eq. (5.1).

## Requirements extracted from 2024b

Section V, Fig. 2/Table II and printed pp. 4258–4259 specify:

| Item | Setting |
|---|---|
| States 1–3 / 4–6 | Position / velocity; equations rotate velocity into inertial position derivatives |
| States 7–9 / 10–12 | Roll, pitch, yaw / angular rates |
| Initial distribution | Uniform; first six coordinates ±0.2; last six zero |
| Sampling | 0.05 seconds, 100 steps, five seconds |
| Noise | Zero-mean Gaussian; covariance diagonal entries `0.05²` first six, `0.01²` last six; added in derivatives |
| Controller citation | Ref. 17: Huang et al., POLAR, ATVA 2022 |
| Coarse surrogate | Every second sample; ReLU `[12,200,400,600]` |
| Expanded surrogate | Analytical interpolation to `[12,200,400,1200]` |

Experiment 2/Table I: confidence 0.9999, shift zero, 40,000 training trajectories, 2,000 LP trajectories, 20,000 calibration trajectories, 64 approx-star sets. Section III uses quantile pinball loss plus `q Σ(1/αj)`, jointly learning predictor/scales. **Inconsistency:** the Experiment 2 paragraph prints `[12,20,400,1200]`, conflicting with the preceding 200-neuron description; both copies contain it. [2024b sections III/V and Tables I/II](https://par.nsf.gov/servlets/purl/10560402).

## Evidence from the older DDReach artifact

All code below was inspected at commit `ad22edbfda50774355af2b46503791709478dce1`. It is evidence of an author implementation, not proof that each script produced the final published table.

- The [controller text](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/quad_controller_3_64) header specifies 12 inputs, three outputs, three hidden layers of 64 neurons. The [reader](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/NN_Reader_for_Quad.m) uses sigmoid hidden activations and leaves the output linear. Subsequent local tests verified matching weights, biases, activations, and sample predictions between `Control.mat` and this text network to numeric tolerance 1e-12.
- The [data entry point](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/main_data_generator_Quad.m) sets 0.1 seconds/50 steps and the matching initial box/covariance. The [generator](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/Quad_12_nln_Datagenerator_ss.m) samples control and noise once per interval, holds both during `ode45`, and sets measurement-noise covariance to zero through its caller. The velocity rotation and negative vertical derivative sign in [Quad_12.m](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/Quad_12.m) should be preserved; replacing body velocity with inertial velocity changes the model.
- The [quantile training script](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Lip_bounded_trainer_traj_qreg_independent/train_quad.py) uses `[12,200,400,600]`, Adam at `1e-3`, batch 600, 200 epochs, confidence `0.9999`, penalty `1e6`, and fixed `q=0.001`. It selects the first 40,200 data columns. Its [trainer](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Lip_bounded_trainer_traj_qreg_independent/trainer.py) learns positive scales through exponentiation, but does not make `q` an optimizer parameter. This is a concrete implementation difference from the paper's trainable-quantile description.
- The inspected [reachability entry point](https://github.com/Navidhashemicodes/DDReach/blob/ad22edbfda50774355af2b46503791709478dce1/Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/Test_max_pysinglemodel_nodist.m) divides each of the six varying input dimensions into two, giving 64 cells, and uses approx-star. It requests 20,000 calibration and **11,000 LP samples**, another difference from Table I. It contains hardcoded local paths and draft-like undefined variables in its later examination section, so it is not a verified turnkey reproduction.

## Reconciliation decisions still required

1. Treat 0.1-second/50-step artifact settings as a plausible coarse-training configuration. **Do not infer** that re-simulating control/noise at that rate equals subsampling trajectories generated at 0.05 seconds. Fix a reference control/noise schedule before generating data.
2. The local check now verifies matching parameters, activations, and predictions between `Control.mat` and the recovered text controller. Confirm the remaining input/output and preprocessing conventions against POLAR and the published benchmark.
3. Resolve the 20-versus-200 width discrepancy using model weights and the experiment-producing script; current training code supports 200, but that is evidence rather than an author clarification.
4. Specify ODE solver tolerances, controller update period versus recorded sample period, stochastic redraw convention, seeds, interpolation at the first missing sample, and sample splits. These are not established by the inspected experiment description alone.
5. Keep the 2024 baseline's quantile/scaling/LP procedure distinct from PCA-DDReach's segmented predictors and PCA residual calibration when defining the comparison.

Assessment: this reference substantially reduces the hovering benchmark's specification gap. It does not by itself resolve numerical execution fidelity. The remaining issues are concrete enough to test with a small simulator/controller cross-check before full training.
