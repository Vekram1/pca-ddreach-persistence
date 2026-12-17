"""Render the development ellipsoid comparison and write its results tables."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ddreach_baseline import digest


def render(root, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    report = json.loads((out/'report.json').read_text())
    config = json.loads((out/'config.json').read_text())
    if report['status'] != 'completed_development_pilot' or digest(out/'config.json') != report['config_sha256']:
        raise ValueError('Incomplete or changed pilot configuration')
    for name, checksum in report['files'].items():
        if digest(out/name) != checksum:
            raise ValueError('Changed pilot artifact')
    for name, checksum in config['frozen_inputs'].items():
        if digest(root/name) != checksum:
            raise ValueError('Frozen baseline input changed')
    cache = root/'output/reachability/hover_family_v2_training'
    cache_report = json.loads((cache/'training_envelope_report.json').read_text())
    if cache_report['envelopes_sha256'] != digest(cache/'training_envelopes.npz'):
        raise ValueError('Changed training-band cache')
    arrays, training = np.load(out/'envelopes.npz'), np.load(cache/'training_envelopes.npz')
    times = arrays['time']
    if not np.array_equal(times, training['time']):
        raise ValueError('Plot time indexing mismatch')
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 9), sharex=True)
    for s, ax in enumerate(axes.flat):
        empirical_lower, empirical_upper = training['empirical_lower'][:, s], training['empirical_upper'][:, s]
        quantiles = training['empirical_quantiles'][:, :, s]
        ax.fill_between(times, empirical_lower, empirical_upper, color='#e2efe0', label='Training range')
        ax.fill_between(times, quantiles[0], quantiles[4], color='#b8dcb8', label='90% training band')
        ax.fill_between(times, quantiles[1], quantiles[3], color='#91c391', label='50% training band')
        ax.plot(times, quantiles[2], color='#669966', lw=.7)
        box_low, box_high = arrays['box_lower'][:, s], arrays['box_upper'][:, s]
        ellipse_low, ellipse_high = arrays['ellipsoid_lower'][:, s], arrays['ellipsoid_upper'][:, s]
        ax.plot(times, box_low, color='#204be0', lw=1.1, label='2025 PCA box')
        ax.plot(times, box_high, color='#204be0', lw=1.1)
        ax.plot(times, ellipse_low, color='#d17b00', lw=1.15, label='Ellipsoid pilot')
        ax.plot(times, ellipse_high, color='#d17b00', lw=1.15)
        lo = min(empirical_lower.min(), box_low.min(), ellipse_low.min())
        hi = max(empirical_upper.max(), box_high.max(), ellipse_high.max())
        margin = max((hi-lo)*.045, 1e-5)
        ax.set(xlim=(0, 5), ylim=(lo-margin, hi+margin), title=f'$x_{{{s+1}}}$', xlabel='Time (seconds)')
        ax.set_xticks(np.arange(6)); ax.tick_params(labelbottom=True, labelsize=8); ax.grid(alpha=.15)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, fontsize=8.5, bbox_to_anchor=(.5, .003))
    fig.suptitle('Ellipsoid-only development pilot versus the frozen 2025 PCA box\n'
        'Same predictors, centers, bases and scales; separate calibration at nominal 99.99%. Existing data reused for development.', fontsize=11.5)
    fig.tight_layout(rect=(0, .035, 1, .94))
    figure = out/'comparison.png'; fig.savefig(figure, dpi=160); plt.close(fig)
    volume = report['calibrated_error_volume_ratio']
    integrated = report['primary_normalized_integrated_width']
    table = f'''| Method | Calibrated radius | Normalized integrated width | Relative 12D error volume | Error-region inclusion | Projection inclusion |
| --- | --- | --- | --- | --- | --- |
| Frozen 2025 PCA box | {report['box_calibration']['threshold']:.6f} | 1.000000 | 1.000000 | 29,999 / 30,000 | 30,000 / 30,000 |
| Ellipsoid-only pilot | {report['ellipsoid_calibration']['threshold']:.6f} | {integrated:.6f} | {volume:.6f} | {30000-report['ellipsoid_error_region']['failures']:,} / 30,000 | {30000-report['ellipsoid_projection_inclusion']['failures']:,} / 30,000 |
'''
    state_table = '| State | Ellipsoid / box integrated width | Width reduction |\n| --- | --- | --- |\n'
    for state, ratio in report['per_state_integrated_width_ratio'].items():
        state_table += f'| {state} | {ratio:.6f} | {100*(1-ratio):+.2f}% |\n'
    (out/'results_table.md').write_text(table+'\n'+state_table)
    mat_path = out/'matlab_validation.json'
    mat = json.loads(mat_path.read_text()) if mat_path.exists() else None
    validation = (f"MATLAB independently checked all {mat['trajectory_count']:,} scores. Maximum box-score difference "
                  f"is {mat['maximum_box_score_difference']:.3g}; maximum ellipsoid-score difference is "
                  f"{mat['maximum_ellipsoid_score_difference']:.3g}." if mat else 'Independent MATLAB score verification is pending.')
    doc = f'''# Ellipsoid-only development pilot

Completed November 12, 2026. This implements the first candidate in the
[conservatism proposal](conservatism-extension-proposal.md). The predeclared primary
width metric improves by **{report['primary_width_reduction_percent']:.2f}%** against
the frozen reconstructed 2025 box. The calibrated error volume is about
**{1/volume:.1f} times smaller**. These are development results, not a new final
held-out claim or a measured final-flowpipe volume reduction.

## Controlled change

All 100 networks, residual means, full 12D PCA bases, training-maximum scales and
exact surrogate extrema are unchanged. Each trajectory still yields a single
maximum over all 100 future times. The box score takes the infinity norm of the
normalized principal residual; the ellipsoid takes its Euclidean norm. No PCA
direction is dropped. Each fixed score is calibrated independently on the same
existing 20,000 trajectories, using one-based rank 20,000 at target 0.9999 and shift 0.

The radii have different score units and cannot be compared directly as widths.
For direction a, error support is `rho_box * ||diag(omega) V^T a||_1` for the box,
and `rho_ellipsoid * ||diag(omega) V^T a||_2` for the ellipsoid. The fitted mean
is added without scaling. Adding these supports to the same exact surrogate
extrema gives the reported coordinate envelopes. Time zero is unchanged.

## Results table

{table}

The primary metric integrates width over 0–5 seconds for each state, divides by
that state's frozen box integral, then averages all 12 dimensionless ratios.
Ellipsoid bounds are narrower at {report['coordinate_width_ratio']['narrower']} of
1,200 future state/time coordinates. The median coordinate-width ratio is
{report['coordinate_width_ratio']['median']:.6f}.

{state_table}

Most states improve, especially roll, pitch and their rates. The w and yaw
integrated widths increase by 3.37% and 6.74%, respectively. No claim of uniform
set containment or dominance is made.

![Comparison](../output/extensions/ellipsoid_pilot_v1/comparison.png)

## Coverage interpretation

The previous calibration and evaluation datasets are now development data for
extension design. No fresh final calibration or final test trajectories were used.
Both error regions include 29,999 of 30,000 development trajectories, but their
exceptions differ: box index 11,941; ellipsoid index
{report['ellipsoid_error_region_failed_indices']}. Indices are zero-based.
The two-sided descriptive 95% binomial interval for either error inclusion rate
is [99.981429%, 99.999916%]. These intervals are descriptive of exposed data, not
independent post-selection performance guarantees.

All development trajectories satisfy both coordinate envelopes. Projection
containment does not establish full joint membership. The baseline's separately
verified joint-membership certificates remain in the earlier experiment, but
joint membership for the ellipsoid's exception is not checked in this pilot.
Therefore the fair coverage comparison above uses the same sufficient
whole-trajectory error-region event for both methods.

## Runtime and verification

The shared calibration-cohort pass took {report['timings']['calibration_cohort']['wall_seconds']:.3f} seconds;
the development-evaluation pass took {report['timings']['development_cohort']['wall_seconds']:.3f} seconds.
These passes compute both methods. Shape-specific score work took
{report['timings']['calibration_cohort']['box_score_seconds']:.3f} / {report['timings']['calibration_cohort']['ellipsoid_score_seconds']:.3f} seconds
(box / ellipsoid) on calibration, and
{report['timings']['development_cohort']['box_score_seconds']:.3f} / {report['timings']['development_cohort']['ellipsoid_score_seconds']:.3f} seconds
on evaluation. Ellipsoid scoring includes geometry validation, so this is not an
optimized norm-throughput benchmark. Both methods reuse the same existing exact
surrogate bounds; no additional surrogate reachability run or retraining was needed.

The original box scores reproduce the saved calibration and evaluation scores
with maximum absolute difference zero, and reconstructed box envelopes reproduce
the frozen result. {validation}

Analytic tests cover a shifted/rotated ellipse, known extremizing support points,
area, zero-radius/zero-scale behavior, the final time and coordinate, whole-trajectory
scoring, calibration compensation under uniform scale changes, and a real MAT
cohort reader that leaves frozen inputs unchanged and rejects corrupted bytes.
The public-interface tests were run failing before the new behavior was implemented.

## Reproduction and next step

```sh
.venv/bin/python python/ellipsoid_pilot.py
/Applications/MATLAB_R2025b.app/bin/matlab -batch "addpath('matlab');verify_ellipsoid_pilot"
MPLCONFIGDIR=/private/tmp/pca-ddreach-mpl .venv/bin/python python/plot_ellipsoid_pilot.py
MPLCONFIGDIR=/private/tmp/pca-ddreach-mpl .venv/bin/python -m pytest python -q
```

The pilot refuses an existing output directory; use the preserved run for
verification or provide `--output` with a new directory. Plotting can be repeated
from saved artifacts. Outputs are under `output/extensions/ellipsoid_pilot_v1/`,
with frozen configuration, source copies, both score vectors, envelopes, tables
and provenance. Original baseline artifacts are preserved.

This is positive development evidence for the shape-only extension. Freeze the
candidate and tradeoff criteria before using fresh final calibration and test
data. Recalibrate both the baseline and candidate on the same new independent
calibration pool, then evaluate on a fresh common test set. The development gain
must not be reported as independently confirmed until that step is complete.
'''
    doc_path = root/'docs/ellipsoid-pilot-results.md'; doc_path.write_text(doc)
    presentation = dict(status='rendered', stage='development_only', figure=str(figure.relative_to(root)),
        figure_sha256=digest(figure), report_sha256=digest(out/'report.json'),
        table_sha256=digest(out/'results_table.md'), document_sha256=digest(doc_path), source_sha256=digest(Path(__file__)))
    (out/'presentation.json').write_text(json.dumps(presentation, indent=2)+'\n')
    print(json.dumps(presentation, indent=2))
    return presentation


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=root/'output/extensions/ellipsoid_pilot_v1')
    args = parser.parse_args()
    render(root, args.output)
