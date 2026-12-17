# PCA-DDReach reproduction plan

**November 24 completion:** the original hovering reproduction and the
[final geometry experiment suite](final-research-results.md) are complete.
The extension study adds 130,000 fresh trajectories, five fixed methods,
repeated calibration, coverage sensitivity, 26 verification directions and 120
synthetic cases. The December 1 update can now focus on presenting the results;
the other full paper benchmarks and localization/temporal algorithms remain
future scope. The schedule and feasibility notes below record the original plan.

Planning date: October 30, 2026. Target completion: November 24, 2026.

## Decision

Proceed with a staged reproduction. There are 25 calendar days available. A defensible reproduction of the core method and the short quadcopter comparison is a reasonable target, subject to a working simulator and reachability backend. Reproducing all three experiments is a conditional target, not yet an established capability.

The largest uncertainty is recovering the precise experimental inputs, followed by star-set reachability compatibility and runtime. GPU access alone does not resolve these uncertainties. As of November 2, the 42,000-trajectory training and 20,000-trajectory calibration datasets are complete and validated under a documented timing assumption; no full paper experiment has been reproduced yet. The November 1 diagnostic showed preliminary qualitative consistency with Figure 3; see [the comparison note](figure3-simulation-comparison.md) and [the frozen dataset protocol](hover-dataset-protocol.md).

The user permits reuse of available author code, has MATLAB and an M1 Mac, and may have SeaWulf access. The project should remain executable locally until cluster access is confirmed.

## Evidence and experimental targets

Use the [published paper record](https://proceedings.mlr.press/v288/hashemi25a.html) as the target version; reconcile any differences against the [conference PDF](https://neus-2025.github.io/files/papers/paper_93.pdf) and [arXiv description](https://arxiv.org/html/2505.14935v1). See [the source audit](pca-ddreach-source-audit.md) for inspected code, pinned revisions, and unresolved inputs.

The following settings are transcribed from Table 1 and Appendix A; counts are training/calibration trajectories, not scalar observations. [Paper](https://arxiv.org/html/2505.14935v1#S4).

| Target | Horizon and network | Training / calibration | Coverage / shift | Reachability |
| --- | --- | --- | --- | --- |
| 1: hovering quadcopter, Figure 3 | 12 states; 100 steps at 0.05 s; [12,24,12] | 42,000 / 20,000 | 99.99% / 0 | exact-star; compare with 2024 baseline |
| 2: goal-reaching quadcopter, Figure 4 | 12 states; 5,000 steps at 0.001 s; evaluate steps 500–5,000; [12,24,12] anchors | 20,000 / 20,000 | 99.99% / 0 | exact-star; 451 trained anchors and 4,501 evaluated times |
| 3: hybrid powertrain, Figure 5 | 27 states; 4,000 steps at 0.0005 s; [27,54,27] anchors | 10,000 / 10,000 | 95% / 0.04 | approx-star; 400 trained models |

The method uses initial-state-to-segment predictors, full-basis residual PCA, a trajectory-wide maximum score, separate conformal calibration, and inflation of verified surrogate sets. The paper reports training with 18 CPU workers. [Sections 2–4](https://arxiv.org/html/2505.14935v1).

### Required 2024 references for the quadcopter

The two quadcopter tasks have distinct source references. Read the relevant older paper and artifact before fixing each simulator configuration:

| PCA-DDReach experiment | Required reference | Purpose |
| --- | --- | --- |
| 1: hovering | Hashemi, Lindemann, Deshmukh (2024b), [Statistical Reachability Analysis of Stochastic Cyber-Physical Systems Under Distribution Shift](https://arxiv.org/abs/2407.11609), Experiment 2 | Recover the hover benchmark and complete comparison baseline; inspect the DDReach artifact alongside the paper |
| 2: sequential goal-reaching | Hashemi, Hoxha, Prokhorov, Fainekos, Deshmukh (2024a), [Scaling Learning-based Policy Optimization for Temporal Logic Tasks by Controller Network Dropout](https://arxiv.org/html/2403.15826v2#S5.SS1), Section 5.1 | Recover vehicle dynamics, task, initial set, and time-dependent controller; inspect STL_dropout |

This mapping is explicit in PCA-DDReach [Appendices A.1 and A.2](https://arxiv.org/html/2505.14935v1#A1). Use PCA-DDReach for its experiment-specific sampling, noise, surrogate, and calibration settings; use the cited papers to fill inherited details. Record every unresolved conflict rather than silently selecting a value. Detailed hovering findings are in [the 2024 reference notes](quadcopter-2024-reference-notes.md).

For the goal-reaching case, source reconciliation already has concrete issues. The inspected [STL_dropout model.m](https://github.com/Navidhashemicodes/STL_dropout/blob/2810237aeadcf83cabb2a300019800a8aae3449b/MATLAB_known_model/Dyn_pro_Criticaltime_waypoint_SaferesmoothingTotalSTL2LB_dp_taliro/Test/12_dim_Quad_submitted_init_uncertainty/model.m) advances a 0.1-second controller interval using 100 explicit Euler substeps and scales actuator commands as `0.5*tanh(a/10)+0.5`; the 2024a paper's Equation (6) writes `0.5*(tanh(0.5*a)+1)`. Its [Result_plotter.m](https://github.com/Navidhashemicodes/STL_dropout/blob/2810237aeadcf83cabb2a300019800a8aae3449b/MATLAB_known_model/Dyn_pro_Criticaltime_waypoint_SaferesmoothingTotalSTL2LB_dp_taliro/Test/12_dim_Quad_submitted_init_uncertainty/Result_plotter.m) feeds integer step indices to the policy. Reducing the trajectory sampling interval to 0.001 seconds therefore requires an explicit decision about controller update timing and time-input conversion. Also reconcile the sign of the first angular-acceleration coupling term between Equation (6) and [Quad_12.m](https://github.com/Navidhashemicodes/STL_dropout/blob/2810237aeadcf83cabb2a300019800a8aae3449b/MATLAB_known_model/Dyn_pro_Criticaltime_waypoint_SaferesmoothingTotalSTL2LB_dp_taliro/Test/12_dim_Quad_submitted_init_uncertainty/Quad_12.m). These are unexecuted source observations, not validated corrections.

## What counts as success

**Core deliverable:** independently implement the statistical method; validate its geometry and calibration; reproduce Experiment 1 with the resolved benchmark inputs and a sound reachability backend; regenerate comparison plots and measured results through documented commands. If inputs differ, call this a method reproduction on a reconstructed benchmark and describe each difference.

**Complete experimental deliverable:** additionally reproduce the long-horizon quadcopter and exact 27D hybrid powertrain configurations, including interpolation and shifted deployment evaluation. Retain this as the intended scope while the early gates are assessed.

**Exact numerical agreement:** attempt only where the authors' settings/checkpoints are known. Report numerical differences openly. Do not promise identical training weights, plots, or wall-clock times without matching software, inputs, and hardware.

Preserve room for explanation and analysis. A complete report with one faithfully reproduced experiment is preferable to three unfinished runs; any reduced scope must be explicitly reported.

## Local feasibility

Read-only inspection on October 30 found an Apple M1 Max, 10 CPU cores, 64 GB RAM, and approximately 370 GiB free disk space. MATLAB R2025b Update 5 was subsequently verified through a successful batch launch outside the sandbox. The 100-trajectory pilot generated in approximately five seconds. On November 2, Optimization Toolbox was installed using the existing license and matching release/update. NNV exact-star and approximate-star pass an analytic check; LP-backed approximate-star propagation and LP coordinate bounds pass checks on all three development models. See [the backend report](endpoint-training-and-nnv-smoke.md). Sample generation uses base MATLAB functions.

The project now uses an isolated Python 3.12.8 environment in `.venv`, with NumPy, SciPy, PyTorch, matplotlib, and pytest pinned in `requirements-training.lock.txt`. The 100-network selection/refit run completed locally with four CPU worker processes. The original default Python 3.14.6 environment is not used for this training pipeline.

Estimated raw float64 storage, calculated as trajectory count × steps × state dimension × 8 bytes:

| Dataset | One array | Consequence for implementation |
| --- | --- | --- |
| Experiment 1 training | 0.403 GB | Suitable for the first local end-to-end run |
| Experiment 2, each split | 9.60 GB | Training plus calibration is 19.20 GB before copies and residuals |
| Experiment 3, each split | 8.64 GB | Training plus calibration is 17.28 GB before copies and residuals |

These are storage estimates, not measured peak memory. Use chunked arrays, batches, and streaming calibration. Keep time-local PCA blocks; avoid constructing dense matrices over an entire long trajectory. Start with a small worker count and measure memory before increasing it. Reserve extra storage for checkpoints and intermediate results.

Use SeaWulf if access is confirmed and profiling shows a benefit. First verify account access, MATLAB/toolbox availability, job limits, storage, and a tiny submitted job. Plan for the overhead of moving data and reproducing environments. Do not make the first successful run depend on cluster setup.

## Dependency gates, due November 2

1. **Surrogate reachability:** run a small ReLU network through NNV with a usable LP solver. Check returned bounds against an analytically solvable example and confirm exact-star and approx-star entry points. Record versions and solver tolerances. A working MATLAB installation is only the start of this gate.
2. **Hover simulator/data:** controller and dynamics are recovered, the binary/text controller agreement is verified, and the training/calibration datasets are complete. The 0.05-second controller/noise update convention was frozen after a timing-sensitivity check and remains an explicit reconstruction assumption. See [the data guide](../data/README.md). Generate a separately seeded evaluation dataset later; preserve calibration data for calibration only.
3. **Baseline:** reconcile the 2024b paper's coarse training grid and analytical output expansion with the released code; resolve its conflicting architecture descriptions and recover scale selection and reachability settings. Separate reuse of saved author results from results rerun here. An axis-aligned error-box ablation alone is not a reproduction of the complete baseline.
4. **Long-horizon controller:** load the candidate policy checkpoint and confirm its task and state/time input convention.
5. **Powertrain:** identify the exact 27D model, initial set, mode guards/resets, and stochastic simulation convention. The five-state fuel-control example in DDReach and other CORA dimensions cannot substitute for it under an exact-reproduction claim.

If a missing input requires author clarification, prepare a short request with exact filenames/settings needed. Sending it requires the user's instruction. Continue the feasible work while awaiting any response.

At the gate review, publish a simple status for each experiment: inputs verified, reconstructed with documented deviations, or unavailable. If the 27D model is unresolved on November 2, keep looking within a bounded effort budget while proceeding with the quadcopter pipeline. Do not allocate the final week to inventing the missing benchmark.

## Implementation approach

Prefer an independent implementation of the PCA/conformal core and experiment orchestration, with established NNV reachability. Reuse simulator/controller artifacts where appropriate and record their provenance. Start in MATLAB if that gives the shortest consistent path through simulation, training, and NNV; use Python for training or analysis only where interoperability is demonstrated. A Python-only implementation of star reachability would add substantial scope and should trigger a schedule review.

**Training-loss evidence gap (November 2):** [the version/artifact search](pca-ddreach-training-loss-search.md) found no explicit surrogate-loss specification in the arXiv PDF/source, published PDF, or accessible first-party supporting materials. The 2024 baseline explicitly defines a quantile objective; inheritance by PCA-DDReach's independent segment networks is unverified. Do not present MSE or a segmented adaptation of the quantile objective as a confirmed author setting. Seek experiment-producing code or clarification, or explicitly document and evaluate the chosen objective as a reproduction assumption.

**Accepted training decision (November 2):** the user selected the 2024 quantile-plus-width loss as the reproduction assumption. It is applied independently to each time-step surrogate with separate learned q and alpha, following the paper's trainable-q formulation. Keep whole-trajectory PCA conformal calibration separate. The per-segment adaptation and numerical choices are recorded in [the training protocol](surrogate-training-protocol.md) and `configs/hover_surrogate_training.json`. All 100 full-data refits and their residual PCA geometries are now complete and MATLAB-verified.

Keep five interfaces small and inspectable:

- A simulator takes an initial state, time grid, random seed, and noise configuration and returns a trajectory with explicit state order.
- A surrogate predicts each segment from the original initial state and exports weights in a documented format.
- A fitted residual transform stores each segment's mean, orthonormal basis, and positive coordinate scales.
- A calibrator reduces each complete trajectory to one scalar and selects a finite-sample order statistic.
- A reachability adapter maps the initial set through the surrogates and combines it with the calibrated error sets; evaluation produces projections, coverage counts, and timings.

Store benchmark configurations separately from implementation. Each run must capture code revisions, artifact hashes, seeds, split identifiers, numerical precision, tool/solver versions, worker count, and timings. Keep large generated arrays out of Git.

## Correctness checks before large runs

- Use a hand-checkable correlated error example to verify centering, rotations, inverse transforms, and error-set support bounds. Preserve all PCA directions; rank-deficient data needs explicit treatment of zero scales and unresolved directions.
- Fit transforms/scales without calibration or test leakage. Freeze the score before calibration. One score must take the maximum over every included state and time; per-time 99.99% coverage does not establish whole-trajectory coverage.
- Implement order statistics with an explicit indexing convention, tie treatment, and rejection of unattainable finite thresholds. Audit the paper's robust calibration expression before adopting it, including its zero-shift behavior.
- For example, applying the paper's Equation (4) literally gives rank 20,000 for L=20,000, coverage 0.9999, shift 0; with L=1,000 it gives rank 1,002, which is outside the calibration sample. A reduced-size debugging run must use a feasible coverage level rather than silently clipping the rank. For L=10,000, coverage 0.95, shift 0.04, the rank is 9,902. These are arithmetic checks, not executed algorithm tests.
- Implement interpolation as a weighted combination of network outputs and preserve that mapping in reachability. Averaging arbitrary trained weights does not generally implement the same function. Resolve anchor/end-point indexing against the claimed evaluation interval.
- Sampled surrogate outputs must lie in verified sets within solver tolerances, but sampling is only a smoke check. Retain a sound backend and an analytical small-network check.
- Treat the powertrain shift radius as an assumption requiring justification or source confirmation. Changing process-noise covariance by a percentage does not itself establish a bound on the complete residual-distribution shift.

## Evaluation and reporting

Measure both the calibrated residual region and the final inflated flowpipe. Report held-out whole-trajectory inclusion, per-state/time projected widths, aggregate width or projection area where comparable, and computation time by phase. Label projection metrics as such; projected widths do not recover full high-dimensional volume or joint membership.

Report whole-trajectory score coverage separately from direct flowpipe membership. Passing the global residual threshold supplies a sufficient inclusion check when the surrogate reachability enclosure is sound; failing that score need not imply exclusion from the final flowpipe. Use joint set membership if reporting that stronger metric, and do not infer it from independent projection plots.

Use the same datasets, seeds where possible, confidence targets, and hardware for fair baseline comparisons. Add two small ablations if time permits: PCA versus an axis-aligned error transform with the same surrogates, and segmented versus monolithic prediction at a tractable horizon. These isolate contributions without mislabeling an ablation as the original baseline.

Separate training, data generation, PCA fitting, calibration, surrogate reachability, plotting, and total runtime. Record whether a timing is per model, serial total, or parallel wall-clock. Do not multiply the paper's average runtime entries into a promised completion time without resolving how they were measured.

High nominal coverage needs careful interpretation. For a fixed fitted/calibrated method, observing no failures over 1,000 tests is weak evidence about a 0.01% failure rate. A zero-failure one-sided 95% binomial upper bound falls below 0.0001 only after 29,956 independent test trajectories (calculated from log(0.05)/log(0.9999)). Use streamed tests and report an interval; empirical results do not replace the conformal assumptions or prove conditional guarantees for every initial state. Do not tune the method on the final test set.

## Calendar and decision points

| Dates | Work | Exit condition |
| --- | --- | --- |
| Oct 30–Nov 2 | Resolve inputs, MATLAB/NNV/solver smoke test, benchmark manifest | Feasibility status for all three experiments; one working simulator and reachability example |
| Nov 3–6 | Statistical core, small analytical checks, reduced end-to-end quad run | Reproducible simulation → fit → calibration → verified inflation → evaluation |
| Nov 7–12 | Full Experiment 1 and baseline comparison | Regenerated Figure 3-style outputs, metrics, recorded deviations |
| Nov 13–18 | Long-horizon quad and powertrain runs where gates passed | Independent run artifacts for each feasible extension; resource measurements |
| Nov 19–21 | Held-out evaluation, necessary reruns, small ablations | Frozen result tables, uncertainty estimates, explanation of mismatches |
| Nov 22–24 | Freeze implementation, regenerate deliverables, write report/demo | Documented commands, figures, evidence trail, limitations, final submission |

November 6 is the backend contingency deadline: if no sound surrogate-reachability path works, reassess the deliverable immediately. A statistical prediction-region demo can still be useful, but must be identified as a reduced project rather than the complete paper method.

November 12 is the scope checkpoint: finish Experiment 1 before expanding further. November 18 is the cutoff for adding benchmark scope. Preserve November 22–24 for the final deliverable.

## Current completed milestone

As of November 4, the reconstructed hovering Experiment 1 is complete. The [experiment report](hover-experiment1-results.md) records all 100 frozen PCA surrogates, full-basis geometry, 20,000-trajectory calibration, 30,000 independently seeded evaluation trajectories, exact ReLU output-coordinate optimization, a pinned author-checkpoint 2024 DDReach baseline with analytic LP scaling and 64 NNV partitions, joint-membership certificates, final comparison figures, quantitative tightness metrics, runtimes and reproducibility commands.

Both constructed flowpipes contain all 30,000 evaluation trajectories at the recorded times. The residual-region events contain 29,999 PCA and 29,996 baseline trajectories; direct membership checks establish inclusion of the exceptional cases. PCA's median projected width is 0.5506 of the reconstructed baseline, while some position/velocity projections remain wider. Its median calibrated 12D error-volume ratio is 0.0004260. The explicit NNV exact-star pilot reached a 180-second operational limit; exact MILP coordinate extrema were used instead and remain a backend deviation. Training-loss, simulator-timing and baseline-interpolation assumptions are preserved in the report. The other two benchmarks remain additional scope.
