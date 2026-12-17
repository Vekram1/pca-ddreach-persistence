# Endpoint training and NNV smoke test

Completed November 2, 2026, with a same-day installation follow-up. Early, middle, and late development models train and export successfully. Conservative and LP-backed NNV star propagation both work locally. Optimization Toolbox is now installed and verified; see the follow-up below.

## Training evidence

The new runs predict states at 0.05 seconds (step 1) and 5 seconds (step 100), complementing the [2.5-second experiment](single-segment-training-results.md). All three use exactly the same 37,800 fitting and 4,200 validation trajectory indices, seed 20261102, network architecture, assumed 2024 loss, Adam settings, and 200-epoch budget. Each segment has separate fitting-derived normalization and learned q/alpha. The 20,000 calibration trajectories remain unopened.

| Prediction time | Constant-mean validation score | Selected surrogate score | Improvement | Selected epoch |
| --- | --- | --- | --- | --- |
| 0.05 seconds | 4.28725 | 4.24488 | 0.99% | 91 |
| 2.5 seconds | 4.12580 | 3.90702 | 5.30% | 195 |
| 5 seconds | 4.10202 | 3.98958 | 2.74% | 129 |

The score is the empirical 0.9999 quantile of the maximum coordinate error divided by fixed fitting-output standard deviations. With 4,200 validation examples, this statistic is close to the largest observed error. These small improvements do not establish generalization or 99.99% coverage. The early and late curves worsen after their best checkpoints, supporting checkpoint selection rather than automatically using epoch 200. Final full-data refitting still needs a fixed stopping rule chosen from development evidence.

The new training loops took 6.21 and 6.34 seconds, excluding data loading and plotting. MATLAB agrees with the two exports within 1.11e-16 and 4.44e-16 over 256 fixtures each. Run configurations, matching source snapshots, split indices, checkpoints, curves, and export-verification reports are saved under:

```text
output/training/segment_001_seed_20261102_q0.001/
output/training/segment_050_seed_20261102_q0.001/
output/training/segment_100_seed_20261102_q0.001/
output/training/three_segment_validation.png
```

The source hashes and exact equality of the three data splits were checked. Each MAT export contains normalization folded into its two affine layers.

## Reachability evidence

Vendored a small unmodified [NNV 2.0 subset at tag cav2023](https://github.com/verivital/nnv/tree/289a58ec3384784e96c6cf29898764681445021f/code/nnv), revision `289a58ec3384784e96c6cf29898764681445021f`. The MIT license and file hashes are retained in [the provenance folder](../third_party/nnv/PROVENANCE.md). This is a pinned implementation choice, not a recovered author version.

`matlab/smoke_test_nnv.m` uses the upstream `LayerS`, `Star`, and `PosLin` classes. It propagates the full original initial box: first six states in [-0.2,0.2], last six fixed at zero. Its method is `relax-star-range` with relaxation factor 1, followed by `estimateRanges`. This uses interval-estimated neuron ranges to build a constrained star and avoids LP calls. The code path is present in [upstream PosLin](https://github.com/verivital/nnv/blob/289a58ec3384784e96c6cf29898764681445021f/code/nnv/engine/nn/funcs/PosLin.m). It is a conservative mathematical relaxation evaluated in ordinary floating point; no directed-rounding certificate is claimed.

Checks performed:

- Analytic mixed-ReLU example: `2*relu(x)+relu(x+3)+7*relu(x-4)+3`, x in [-1,2]. Returned range [5,12] matches the exact range. This exercises crossing, always-active, and always-inactive neurons.
- All three trained networks produce finite star sets and coordinate bounds. Each has 30 predicate variables, including 24 ambiguous ReLU outputs.
- For each network, 10,000 seeded random initial states, all 64 box corners, and the center have explicit predicate witnesses. Reconstructed outputs match direct forward evaluation within 8.89e-16; star inequalities and predicate bounds hold within 8.89e-16. This tests actual star constraints as well as outer coordinate bounds. Sample checks support implementation correctness; the conservative enclosure property comes from the relaxation construction.
- The NNV relaxation and coordinate estimation took approximately 0.005–0.008 seconds per model, excluding sample checks. This is not a timing measurement for the paper's LP-backed method.

The coordinate bounds are loose. For example, at 2.5 seconds the uninflated x/y bounds are approximately [-1.730,1.934] and [-1.903,1.824]. Do not interpret these as the final PCA-DDReach result or as a Figure 3 match.

Before toolbox installation, the test separately attempted `approx-star` and `exact-star` on the analytic network. Both stopped at the upstream solver dispatcher because `linprog` was unavailable. At that point MATLAB R2025b Update 5 reported only MATLAB and Simulink installed; `license('test','Optimization_Toolbox')` returned 1. No GLPK or MOSEK entry points were found on the MATLAB path. The original exception is retained in the original report. The no-LP method was not silently substituted for either attempted method.

Outputs:

```text
output/reachability/nnv_smoke/report.json
output/reachability/nnv_smoke/reachable_stars.mat
```

The report stores method, solver diagnostics, input bounds, source revision, script/export hashes, timings, and witness-check errors. The MAT file retains the three uninflated star sets. Neither trajectory data nor calibration data is read by the smoke test.

## Optimization Toolbox installation and LP-backed follow-up

Installed Optimization Toolbox 25.2 into `/Applications/MATLAB_R2025b.app` using [MathWorks Package Manager](https://www.mathworks.com/help/install/ug/get-mpm-os-command-line.html) 2026.8 for Apple silicon. The command explicitly selected `R2025bU5`, matching the existing installation. MATLAB remains `25.2.0.3177638 (R2025b) Update 5`. MathWorks documents adding products to an existing installation and selecting a specific update in [the install command reference](https://www.mathworks.com/help/install/ug/mpminstall.html).

```sh
/private/tmp/pca-ddreach-mpm install --release=R2025bU5 --destination=/Applications/MATLAB_R2025b.app --products=Optimization_Toolbox
```

The official package manager reported installation complete and exited successfully. `ver('optim')` and a successful solve verify the installed product independently of that message.

`matlab/smoke_test_nnv_lp.m` now checks:

- A known LP optimum: minimize x+2y with x+y>=1 and x,y>=0. `linprog` returns (1,0), objective 1.
- The analytic mixed-ReLU range [5,12] using both LP-backed methods. Approximate-star returns one star; exact-star returns two stars whose union has that range.
- Approximate-star propagation and LP-optimized coordinate bounds over the full initial box for all three trained models. Each passes explicit star-witness and bound checks at the same 10,065 inputs. Maximum reconstruction/constraint errors are below 8.89e-16, with no coordinate-bound violations.
- LP bounds lie within the earlier interval-estimated bounds. The x/y widths are approximately 28–42% smaller across the three models. These are uninflated surrogate bounds, not final calibrated flowpipes.

| Prediction time | Star propagation | Output coordinate LP bounds |
| --- | --- | --- |
| 0.05 seconds | 0.643 seconds | 0.190 seconds |
| 2.5 seconds | 0.170 seconds | 0.070 seconds |
| 5 seconds | 0.084 seconds | 0.046 seconds |

These single-run timings include warm-up effects and are not a formal benchmark. NNV's dispatcher requests `OptimalityTolerance=1e-10`; ordinary floating-point numerical limitations remain. No upstream source was modified. MATLAB's code analyzer reports no issues in the new verification script. No full 24-ReLU exact-star computation was attempted on trained models; exact-star was tested on the analytic example only.

The installation receipt, LP verification report, and three star sets are saved separately from the original no-LP experiment:

```text
output/reachability/nnv_lp_smoke/installation_receipt.json
output/reachability/nnv_lp_smoke/report.json
output/reachability/nnv_lp_smoke/reachable_stars.mat
```

The receipt includes the installer URL, executable hash, selected release/update, installation command, and successful exit status. The report records the toolbox/MATLAB versions, source/script/export hashes, bounds, timings, and witness checks. Calibration and trajectory data are not loaded.

## Reproduction commands and next step

The training runs already exist and the trainer refuses to overwrite them:

```sh
.venv/bin/python python/train_segment.py --step 1 --epochs 200 --seed 20261102 --initial-q 0.001
.venv/bin/python python/train_segment.py --step 100 --epochs 200 --seed 20261102 --initial-q 0.001
```

In MATLAB, from the repository root:

```matlab
addpath('matlab');
verify_surrogate_export('output/training/segment_001_seed_20261102_q0.001/surrogate.mat');
verify_surrogate_export('output/training/segment_100_seed_20261102_q0.001/surrogate.mat');
report = smoke_test_nnv;
lpReport = smoke_test_nnv_lp;
```

The smoke test replaces its own generated report and MAT output on rerun and restores the MATLAB path afterward.

The local solver/backend gate is satisfied for the representative models. Define the full-data refit stopping rule before expanding to the complete surrogate family, and assess whether tighter input partitioning is needed. PCA fitting, conformal calibration, error-set inflation, and held-out evaluation are subsequent stages; none have been run here.
