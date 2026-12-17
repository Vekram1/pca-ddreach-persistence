"""Write the human-readable report from the frozen reconstructed experiment results."""
import json
from pathlib import Path


def write_report(root):
    root=Path(root)
    r=json.loads((root/'output/experiment1/results.json').read_text())
    e=json.loads((root/'output/evaluation/hover_experiment1_v1/report.json').read_text())
    b=json.loads((root/'output/baseline/ddreach_author_checkpoint/report.json').read_text())
    x=json.loads((root/'output/reachability/hover_family_v2_exact_milp/report.json').read_text())
    train=json.loads((root/'output/training/hover_family_v2/summary.json').read_text())
    volumes=r['calibrated_error_volume_ratio']; widths=r['pca_to_baseline_coordinate_width_ratio']
    pca=r['pca_full_flowpipe']; baseline=r['baseline_full_flowpipe']
    text=f'''# Hovering quadcopter Experiment 1: reconstructed reproduction

Completed November 4, 2026. The reconstructed experiment now includes the full
simulation-to-calibration pipeline, a separately implemented 2024 DDReach comparison
using an author checkpoint, globally optimized surrogate coordinate extrema,
30,000 fresh evaluation trajectories, membership certificates, quantitative
tightness metrics, and the final comparison figures.

This is a method and experiment reproduction on a reconstructed benchmark.
It is not a claim of identical authors' data, weights, training settings, or runtime.
The other two PCA-DDReach experiments are outside this completed hovering result.

## Frozen methods and data

PCA-DDReach uses the existing 100 initial-state-to-time predictors, each
12→24→12 with ReLU, refitted on all 42,000 training trajectories. The full 12D
training-residual PCA geometry and the calibration threshold 1.2933732363455923
are unchanged after evaluating test data. There are 20,000 calibration trajectories.

The 2024 comparison reuses the pinned author's 12→200→400→600 checkpoint and
learned positive scales. Its 50 coarse outputs are linearly interpolated to the
100-point grid. At the first missing point, the prediction is `(x0+z1)/2`.
Positive error scales `omega=1/alpha` are interpolated before analytic LP scaling
on 2,000 training-pool trajectories. Separate calibration on all 20,000 reserved
trajectories selects multiplier {b['calibration']['threshold']:.15g}.
This is the monolithic 2024 method, not the earlier same-surrogate axis ablation.
Author training is reused rather than rerun.

The evaluation set contains 30,000 separately seeded trajectories in 32 chunks.
No initial state duplicates another evaluation state or any of the 62,000 training
and calibration states. Models, geometry and thresholds were fixed before testing.

## Reachability and numerical validation

The unmodified NNV exact-star pilot did not finish even the first full network
within a 180-second operational limit. It reached the 15th of 24 uncertain ReLUs.
Instead, each surrogate output minimum and maximum was globally optimized with
an exact binary ReLU encoding using SciPy/HiGHS. All 2,400 optimizations completed
with zero reported primal/dual gap. Direct network evaluation at the optimizer
witnesses agrees within {x['max_witness_error']:.3g}. Bounds use the outward dual
bound plus documented numerical padding. As with NNV LPs, these calculations use
floating-point solvers; there is no interval-arithmetic proof of solver internals.

This reproduces the exact image's coordinate supports within solver tolerances,
but does not construct the explicit NNV exact-star union used in the paper.
The prior approximate-star results remain available. The median ratio of final
exact-output PCA widths to approximate-star PCA widths is
{r['exact_to_approx_pca_width_ratio_median']:.4f}.

The 2024 baseline uses NNV approximate-star propagation on all 64 prescribed input
partitions, retaining the input dependence of the first interpolation boundary.
Every saved partition and model hash is checked before taking the union's
coordinate extrema and adding the calibrated axis-error supports.

## Independent coverage results

| Method | Inside calibrated error region | Inside constructed whole-trajectory flowpipe |
| --- | --- | --- |
| PCA-DDReach reconstruction | 29,999 / 30,000 (99.9967%) | {30000-pca['failures']:,} / 30,000 ({100*pca['coverage']:.4f}%) |
| 2024 author-checkpoint reconstruction | 29,996 / 30,000 (99.9867%) | {30000-baseline['failures']:,} / 30,000 ({100*baseline['coverage']:.4f}%) |

An error-region miss is not automatically a flowpipe miss. The error event uses
the prediction at the actual initial state and is a sufficient certificate.
The flowpipe contains predictions over the whole initial-state support.
For PCA's exceptional trajectory, exact ReLU feasibility finds directly checked
membership witnesses at the three affected steps, 77–79. Other segments already
have the original-initial-state certificate. The resulting set is the Cartesian
product of per-segment neural images plus the PCA boxes, as in the segmented
construction; the witnesses need not share an initial input across segments.

For the four baseline exceptions, LP feasibility is checked against the complete
1,200-dimensional monolithic star plus calibrated error box, rather than checking
each coordinate independently. Saved predicates are directly checked against all
constraints and bounds. Certificate files retain any cases that fail these checks.

For PCA's full flowpipe, the exact two-sided 95% binomial coverage interval is
[{100*pca['two_sided_95_coverage_interval'][0]:.6f}%, {100*pca['two_sided_95_coverage_interval'][1]:.6f}%].
Its one-sided 95% upper failure-probability bound is
{pca['one_sided_95_failure_upper']:.9g}. These are evaluation intervals for the fixed
constructed flowpipe. They do not establish per-initial-state guarantees or
continuous-time coverage between the 100 recorded samples. The conformal guarantee
remains marginal under the specified no-shift/exchangeability assumptions.

## Tightness results

The calibrated 12D PCA error-set volume divided by the baseline error-box volume
has median **{volumes['median']:.6g}**: approximately **{1/volumes['median']:.1f} times smaller**.
PCA has smaller error volume at {volumes['smaller_time_steps']} of 100 future times.
This is error-set volume, not the volume of the final reachable set.

For the final projected flowpipes, the median blue/red coordinate-width ratio is
**{widths['median']:.4f}**. PCA is narrower at **{widths['narrower_coordinates']} of 1,200**
future state/time coordinates. Width ratios range from {widths['min']:.4f} to
{widths['max']:.4f}. PCA therefore does not dominate every plotted coordinate.
The file `output/experiment1/results.json` contains integrated width ratios per
state and exact projected error areas for x/y, roll/roll-rate and pitch/pitch-rate.
Smaller high-dimensional volume can coexist with wider coordinate projections.

![Comparison](../output/figures/hover_experiment1_comparison.png)

[Zoomed comparison](../output/figures/hover_experiment1_comparison_zoom.png)

![Tightness metrics](../output/figures/hover_experiment1_tightness.png)

## Measured runtimes

| Phase | Local measurement |
| --- | --- |
| PCA surrogate development selection plus full-data refits | {train['selection_and_refit_seconds_sum']:.2f} cumulative model seconds across 4 workers |
| Exact output-coordinate optimization, all 100 models | {x['wall_seconds']:.2f} wall seconds across 4 workers; {x['cumulative_model_seconds']:.2f} cumulative model seconds |
| 2024 baseline reachability, 64 partitions | {r['baseline_reachability_cumulative_seconds']:.2f} cumulative partition seconds across 4 workers |
| Baseline LP scaling plus calibration | {b['runtime_seconds']:.2f} seconds |
| Held-out score evaluation and disjointness audit | {e['runtime_seconds']:.2f} seconds |

The author baseline's original training time is not a local measurement. These
values use different hardware/backends/workloads from the paper and do not
reproduce its reported speed comparison. Dataset generation and process-launch
logs are retained under `output/experiment1_jobs/`; wall and cumulative times
must not be conflated.

## Unresolved fidelity differences

1. The reconstructed simulator records and redraws held derivative noise/control
   at 0.05 seconds. The precise original update schedule remains unknown.
2. PCA-DDReach's exact training loss was unavailable. The user-authorized segmented
   adaptation of the 2024 quantile-plus-width loss and the documented checkpoint
   selection rule remain assumptions.
3. Exact MILP coordinate optimization replaces explicit NNV exact-star enumeration.
4. The 2024 checkpoint's original training data are unavailable. The first fine
   interpolation boundary and scale interpolation conventions are documented
   assumptions. The stated analytic LP replaces an unnecessary, infeasible
   preliminary quantile calculation in the released LP helper.

The evidence supports completion of this reconstructed hovering experiment and
comparison. It supports reduced error-set volume and the measured projected-width
results above; it does not justify identical-numerical-result or full-paper claims.

## Sources and reproduction

- [PCA-DDReach 2025, Sections 2–4 and Appendix A.1](https://arxiv.org/html/2505.14935v1).
- [DDReach 2024, Sections 4–5](https://arxiv.org/html/2407.11609v1).
- [Pinned baseline execution audit](hover-baseline-execution-audit.md).
- [Training assumptions](surrogate-family-training.md).
- [PCA geometry](pca-residual-geometry.md).
- [Calibration verification](calibration-calculation-verification.md).

The following commands produce the new stages after the existing frozen training
and calibration pipeline. Existing fit/evaluation output folders are protected
against overwrite; use preserved artifacts for verification or a new directory
for a fresh run. Baseline partitions and exact model bounds support verified resume.

```sh
.venv/bin/python python/compute_exact_hover_bounds.py
.venv/bin/python python/ddreach_baseline.py
# Generate each part with MATLAB; four independent processes were used locally.
# generate_hover_evaluation('data/generated/hover_exp1_evaluation_v1/part_01',7500,1000,821000)
# Repeat parts 02–04 with seed bases 822000, 823000, 824000.
.venv/bin/python python/evaluate_hover_experiment.py
.venv/bin/python python/certify_hover_exceptions.py
# MATLAB: compute_ddreach_baseline_reach(1:64); finalize_ddreach_baseline;
# MATLAB: certify_ddreach_evaluation_exceptions;
MPLCONFIGDIR=/private/tmp/pca-ddreach-mpl .venv/bin/python python/finish_hover_experiment.py
.venv/bin/python python/write_hover_experiment_report.py
```

Final machine-readable results: `output/experiment1/results.json`. Scores,
membership witnesses, envelopes, source hashes, model hashes and figure hashes are
retained in their phase-specific output folders. Validation: 51 Python tests and
18 MATLAB tests pass, plus independent MATLAB calibration verification and
end-to-end dataset/solver/witness checks.
'''
    path=root/'docs/hover-experiment1-results.md';path.write_text(text)
    print(path)


if __name__=='__main__':
    write_report(Path(__file__).resolve().parents[1])
