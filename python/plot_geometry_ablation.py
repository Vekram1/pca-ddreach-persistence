"""Present the four-way geometry ablation without conflating width and volume."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ddreach_baseline import digest


def render(root,out):
    root,out=Path(root).resolve(),Path(out).resolve()
    r=json.loads((out/'report.json').read_text());config=json.loads((out/'config.json').read_text())
    if r['status']!='completed_development_ablation' or digest(out/'config.json')!=r['config_sha256']:
        raise ValueError('Changed or incomplete ablation')
    for name,value in r['files'].items():
        if digest(out/name)!=value:raise ValueError('Changed ablation artifact')
    for name,value in config['frozen_inputs'].items():
        if digest(root/name)!=value:raise ValueError('Frozen input changed')
    keys=['axis_box','axis_ellipsoid','pca_box','pca_ellipsoid']
    labels=['State-axis box','State-axis ellipsoid','PCA box (2025)','PCA ellipsoid (pilot)']
    colors=['#777777','#548f7c','#204be0','#d17b00']
    m=r['metrics'];positions=np.arange(4)
    widths=[m[k]['normalized_integrated_width'] for k in keys]
    volumes=[m[k]['median_12d_error_volume_ratio'] for k in keys]
    misses=[m[k]['error_region_inclusion']['failures'] for k in keys]
    projected_misses=[m[k]['projection_inclusion']['failures'] for k in keys]
    fig,axes=plt.subplots(1,3,figsize=(14,4.9),sharey=True,gridspec_kw={'width_ratios':[1,1.1,1.1]})
    axes[0].barh(positions,widths,color=colors,height=.55)
    axes[0].set_yticks(positions,labels);axes[0].invert_yaxis()
    for j,value in enumerate(widths):axes[0].text(value+.02,j,f'{value:.3f}',va='center',fontsize=9)
    axes[0].axvline(1,color='#204be0',ls='--',lw=1)
    axes[0].set(xlim=(0,1.25),xlabel='Normalized integrated width',title='Coordinate widths')
    axes[1].scatter(volumes,positions,c=colors,s=65,zorder=3)
    axes[1].set_xscale('log');axes[1].set_xlim(.003,100)
    for j,value in enumerate(volumes):axes[1].text(value*1.2,j,f'{value:.4g}',va='center',fontsize=9)
    axes[1].axvline(1,color='#204be0',ls='--',lw=1)
    axes[1].set(xlabel='Median volume / PCA-box volume',title='12D error-region volumes')
    axes[1].grid(axis='x',alpha=.15)
    axes[2].barh(positions-.13,misses,color='#8d6060',height=.24,label='Error-region misses')
    axes[2].barh(positions+.13,projected_misses,color='#686868',height=.24,label='Projection misses')
    for j,(error,projection) in enumerate(zip(misses,projected_misses)):
        axes[2].text(error+.15,j-.13,str(error),va='center',fontsize=9)
        axes[2].text(projection+.15,j+.13,str(projection),va='center',fontsize=9)
    axes[2].set(xlim=(0,13.7),xlabel='Misses / 30,000 development trajectories',title='Different inclusion checks')
    axes[2].legend(loc='lower right',fontsize=8.5)
    fig.suptitle('Four-way development ablation: narrow projections and compact joint geometry are different objectives',fontsize=12)
    fig.tight_layout(rect=(0,.07,1,.93))
    fig.text(.5,.025,'Same predictors, centers, training data and surrogate bounds; each variant separately calibrated at nominal 99.99%.',ha='center',fontsize=9)
    figure=out/'comparison.png';fig.savefig(figure,dpi=170);plt.close(fig)
    table='| Coordinates / shape | Width score | Median 12D error volume | Error-region misses | Projection misses |\n| --- | --- | --- | --- | --- |\n'
    for key,label in zip(keys,labels):
        row=m[key]
        table+=f"| {label} | {row['normalized_integrated_width']:.6f} | {row['median_12d_error_volume_ratio']:.6f} | {row['error_region_inclusion']['failures']} / 30,000 | {row['projection_inclusion']['failures']} / 30,000 |\n"
    state_table='| State | State-axis box | State-axis ellipsoid | PCA box | PCA ellipsoid |\n| --- | --- | --- | --- | --- |\n'
    for state in m['pca_box']['per_state_integrated_width_ratio']:
        state_table+='| '+state+' | '+' | '.join(f"{m[k]['per_state_integrated_width_ratio'][state]:.5f}" for k in keys)+' |\n'
    (out/'results_table.md').write_text(table+'\n'+state_table)
    mat_file=out/'matlab_validation.json'
    mat=json.loads(mat_file.read_text()) if mat_file.exists() else None
    validation=(f"Independent MATLAB verification recomputed the axis scales from all {mat['training_count']:,} training trajectories and all four scores on {mat['development_calibration_count']+mat['development_evaluation_count']:,} development trajectories. Maximum scale difference is {mat['max_axis_scale_difference']:.3g}; maximum score difference is {max(mat['max_score_difference_by_variant']):.3g}." if mat else 'Independent MATLAB verification is pending.')
    contrast=r['controlled_contrasts']
    text=f'''# Four-way geometry ablation

Completed November 13, 2026. This is a development comparison on the reconstructed
hovering benchmark. It isolates original-state versus PCA coordinates and box
versus ellipsoid constraints. No new networks or surrogate extrema were fitted.
There is no uniformly best method across the reported metrics.

## Controls and scale fitting

Every variant uses the same 100 frozen predictors and the same residual mean at
each time. PCA variants retain all 12 frozen basis directions and training-maximum
principal scales. Original-axis variants use the identity basis and the maximum
absolute centered physical residual in each coordinate, fitted from all 42,000
training trajectories. These scales were frozen before accessing calibration
trajectories and reproduce the cached centered-axis scales with maximum difference
{r['axis_scale_max_difference_vs_cached_training_fit']:.3g}.

The scale rule is therefore identical in each frame. This compares PCA-oriented
geometry including its corresponding fitted scales, rather than rotating a box
while incorrectly retaining scales defined in a different coordinate system.
The original-axis box is centered at the shared fitted mean. It is not the
origin-centered ablation in earlier plots and is not the monolithic 2024 baseline.

All four methods use the same exposed 20,000 development-calibration trajectories.
Each separately selects rank 20,000 at nominal coverage 0.9999 and shift zero.
Each calibration score is one maximum across the entire 100-step trajectory,
using either the largest normalized component or the normalized Euclidean length.

## Results

Width scores and per-time error volumes are normalized against PCA box = 1.
Width score averages the 12 ratios of integrated coordinate widths. The volume
entry is the median ratio over the 100 future times. These are different metrics;
none is an estimate of the final flowpipe's full-dimensional volume.

{table}

![Comparison](../output/extensions/geometry_ablation_v1/comparison.png)

{state_table}

## What this says about PCA

The original-axis box gives the smallest one-dimensional coordinate widths in
this run. PCA is not required to minimize that metric. However, that box's median
12D error volume is {m['axis_box']['median_12d_error_volume_ratio']:.2f} times the PCA
box's volume, and much larger than the PCA ellipsoid's volume. A narrow marginal
interval can coexist with a large joint region because it ignores correlation.

Within ellipsoids, PCA improves every state's integrated width over the
original-axis ellipsoid. The mean of those paired per-state width ratios is
{contrast['pca_effect_in_ellipsoids']['mean_per_state_integrated_width_ratio']:.6f},
about {100*(1-contrast['pca_effect_in_ellipsoids']['mean_per_state_integrated_width_ratio']):.2f}% narrower.
The median error-volume ratio is
{contrast['pca_effect_in_ellipsoids']['median_error_volume_ratio']:.6f}, or about
{1/contrast['pca_effect_in_ellipsoids']['median_error_volume_ratio']:.1f} times smaller.
This directly shows that the ellipsoid pilot did not make PCA redundant on this
benchmark. The mean of paired state ratios differs from the ratio of two mean
normalized scores; both are defined explicitly to avoid switching denominators.

Within original axes, changing the box to an ellipsoid increases every physical
coordinate's error half-width. This is predictable, not a numerical surprise:
with a diagonal shape in the original coordinates, support along state j is
`rho * scale_j` for either shape, while each L2 trajectory score is at least its
L-infinity counterpart, so the calibrated L2 radius cannot be smaller. Rotation
allows the ellipsoid's square-root-of-squares support to improve some physical
directions relative to a box's sum-of-absolute-contributions support.

The PCA ellipsoid has much smaller error volume and narrower average widths than
the PCA box, but does not dominate the original-axis box on width. This is a
shape/orientation tradeoff, not evidence that every extra geometric ingredient
must improve every measure of conservatism.

## Coverage and limits

Both data pools are development data; no fresh final calibration/test pool has
been generated for this ablation. The original-axis box has 8 sufficient
error-region misses and 2 projected-flowpipe misses. The original-axis ellipsoid
has 11 error-region misses but no projection misses. Both PCA variants retain
the previous single error-region miss, with different exceptional trajectories.

An error-region miss is not necessarily a flowpipe miss. A projection miss does
prove exclusion from the represented flowpipe, up to the stated numerical checks.
Thus at least two development trajectories are outside the original-axis-box
flowpipe, but joint membership of its remaining exceptional cases and the new
ellipsoid exceptions was not computed. Do not turn error-region miss counts into
full joint-flowpipe failure counts. The original-axis-box projection rate is still
99.9933%, illustrating why a few misses alone do not establish failure of a
99.99% nominal procedure.

All four constructions use a conformal score that is mathematically eligible for
marginal calibration when frozen before independent calibration. A single realized
calibration pool does not guarantee conditional coverage of 99.99% for that exact
realized region. The exposed development outcomes neither establish general
superiority nor invalidate the marginal conformal argument. Fresh paired
calibration/testing and repeated calibration draws are needed before selecting
and reporting a final improvement.

## Verification and reproducibility

The two PCA variants reproduce the earlier pilot's scores and envelopes exactly
within the numeric checks; the saved development score differences are zero.
{validation}

New tests cover the shared fixed center, consistent original-axis scale fitting,
hand-computed scores in rotated and unrotated frames, one maximum per whole
trajectory across all recorded times, and rejection of corrupted MAT chunks.
The behavior tests failed on missing calculations before implementation.

```sh
.venv/bin/python python/geometry_ablation.py
/Applications/MATLAB_R2025b.app/bin/matlab -batch "addpath('matlab');verify_geometry_ablation"
MPLCONFIGDIR=/private/tmp/pca-ddreach-mpl .venv/bin/python python/plot_geometry_ablation.py
MPLCONFIGDIR=/private/tmp/pca-ddreach-mpl .venv/bin/python -m pytest python -q
```

The driver refuses existing output directories. Use the preserved completed run
for verification or set a new `--output` path. Numeric arrays, source snapshots,
configuration, all scores, envelopes, detailed tables and hashes are retained in
`output/extensions/geometry_ablation_v1/`. No frozen baseline artifact was changed.

The next scientific decision is which downstream task defines useful tightness:
coordinate constraints, joint state geometry, or temporal properties. Freeze the
desired objective and candidate before fresh final validation. Candidate B is a
separate localization hypothesis and is not needed to explain these results.
'''
    doc=root/'docs/geometry-ablation-results.md';doc.write_text(text)
    presentation=dict(status='rendered',stage='development_only',figure=str(figure.relative_to(root)),
        figure_sha256=digest(figure),table_sha256=digest(out/'results_table.md'),
        document_sha256=digest(doc),report_sha256=digest(out/'report.json'),source_sha256=digest(Path(__file__)))
    (out/'presentation.json').write_text(json.dumps(presentation,indent=2)+'\n')
    print(json.dumps(presentation,indent=2))
    return presentation


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=root/'output/extensions/geometry_ablation_v1')
    args=parser.parse_args();render(root,args.output)
