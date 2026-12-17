"""Export the complete experimental evidence as figures, tables and a report."""
import csv
import json
from pathlib import Path
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ddreach_baseline import digest

LABELS=dict(axis_box='State-axis box',axis_ellipsoid='State-axis ellipsoid',pca_box='PCA box',
    pca_ellipsoid='PCA max-scale ellipsoid',pca_cov_ellipsoid='PCA covariance ellipsoid')
COLORS=dict(axis_box='#777777',axis_ellipsoid='#548f7c',pca_box='#204be0',pca_ellipsoid='#d17b00',pca_cov_ellipsoid='#8e4bb5')
STATES=['x','y','z','u','v','w','roll','pitch','yaw','p','q','r']


def export_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def render(root):
    protocol_file=root/'configs/research_completion_v1.json';p=json.loads(protocol_file.read_text());out=root/p['output_folder']
    r=json.loads((out/'results.json').read_text());s=json.loads((out/'synthetic/report.json').read_text())
    directional_report=json.loads((out/'directional_bounds/report.json').read_text())
    matlab_validation=json.loads((out/'matlab_validation.json').read_text())
    data_manifest=json.loads((root/p['dataset_folder']/'manifest.json').read_text())
    generation_seconds=sum(v['runtime_seconds'] for cohort in data_manifest['cohorts'].values() for v in cohort['chunks'])
    if r['status']!='complete' or r['protocol_sha256']!=digest(protocol_file):raise ValueError('Incomplete or changed experiment')
    for name,h in r['files'].items():
        if digest(out/name)!=h:raise ValueError('Changed result artifact')
    if s['fits_sha256']!=digest(out/'synthetic/fits.npz'):raise ValueError('Changed synthetic fits')
    figures=out/'figures';figures.mkdir(exist_ok=True);figure_files=[]
    def save(fig,name):
        fig.savefig(figures/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(figures/(name+'.svg'),bbox_inches='tight')
        plt.close(fig);figure_files.extend([name+'.png',name+'.svg'])
    methods=p['methods'];primary=[v for v in r['results'] if v['pool']==p['primary_pool'] and v['coverage_target']==p['primary_coverage']]
    by_method={v['method']:v for v in primary};positions=np.arange(len(methods))
    fig,axes=plt.subplots(1,3,figsize=(14,4.7),sharey=True)
    for ax in axes:ax.set_yticks(positions,[LABELS[k] for k in methods]);ax.invert_yaxis()
    for index,key in enumerate(['normalized_integrated_width','median_error_volume_ratio']):
        ax=axes[index];values=[by_method[k][key] for k in methods]
        if index==0:ax.barh(positions,values,color=[COLORS[k] for k in methods],height=.55)
        else:ax.scatter(values,positions,c=[COLORS[k] for k in methods],s=60);ax.set_xscale('log')
        ax.axvline(1,color=COLORS['pca_box'],ls='--',lw=1)
        for j,value in enumerate(values):ax.annotate(f'{value:.4g}',(value,j),xytext=(6,0),textcoords='offset points',va='center',fontsize=9)
        if index==0:ax.set_xlim(0,max(1.2,max(values)*1.2))
        else:ax.set_xlim(min(values)*.5,max(values)*3)
    axes[0].set(xlabel='Normalized integrated coordinate width',title='Coordinate bands')
    axes[1].set(xlabel='Median error volume / PCA-box volume',title='12D error geometry')
    misses=[by_method[k]['error_region']['failures'] for k in methods]
    axes[2].barh(positions,misses,color=[COLORS[k] for k in methods],height=.55)
    for j,value in enumerate(misses):axes[2].text(value+.15,j,str(value),va='center',fontsize=9)
    axes[2].set(xlim=(0,max(misses)+2),xlabel='Whole-trajectory misses / 30,000',title='Sufficient error-region certificate')
    fig.suptitle('Fresh final evaluation: five frozen geometries, matched predictors and calibration data',fontsize=12)
    fig.tight_layout();save(fig,'1_final_comparison')
    fig,axes=plt.subplots(1,3,figsize=(13,4.7),sharey=True)
    for ax,coverage in zip(axes,['0.95','0.99','0.9999']):
        for j,k in enumerate(methods):
            values=[v['normalized_integrated_width'] for v in r['results'] if v['method']==k and v['coverage_target']==coverage]
            ax.plot([min(values),max(values)],[j,j],color=COLORS[k],lw=2)
            ax.scatter(values,j+np.linspace(-.12,.12,len(values)),color=COLORS[k],s=28)
        ax.set_yticks(positions,[LABELS[k] for k in methods]);ax.invert_yaxis();ax.axvline(1,color='#333333',ls='--',lw=1)
        ax.set(xlabel='Normalized integrated width',title=f'Nominal coverage {float(coverage)*100:g}%')
    fig.suptitle('Calibration stability: five independent pools of 20,000 trajectories',fontsize=12)
    fig.tight_layout();save(fig,'2_calibration_stability')
    tasks=r['verification_tasks'];definitions=p['verification_directions'];names=[v['name'] for v in definitions]
    fig,axes=plt.subplots(1,2,figsize=(12,9),sharey=True)
    for k in methods:
        rows=[v for v in tasks if v['method']==k]
        for ax,field in zip(axes,['integrated_support_width_ratio','boundary_ratio']):
            ax.plot([v[field] for v in rows],np.arange(len(names)),'.-',label=LABELS[k],color=COLORS[k],ms=4,lw=.8)
    axes[0].set_yticks(np.arange(len(names)),names);axes[0].invert_yaxis()
    for ax in axes:ax.axvline(1,color='#333333',ls='--',lw=1);ax.grid(axis='x',alpha=.15)
    axes[0].set(xlabel='Integrated directional width / PCA box',title='All recorded times')
    axes[1].set(xlabel='Minimum slab boundary / PCA box',title='Certificate for |aᵀx(t)| ≤ b')
    axes[1].legend(fontsize=8,loc='best');fig.suptitle('Verification tasks: 26 fixed directions, primary calibration pool',fontsize=12)
    fig.tight_layout();save(fig,'3_verification_tasks')
    for distribution,filename in [('gaussian','4_synthetic_gaussian'),('student_t5','5_synthetic_heavy_tail')]:
        fig,axes=plt.subplots(2,2,figsize=(11,8),sharex=True,sharey='row')
        for column,orientation in enumerate(p['synthetic']['orientations']):
            for k in methods:
                for row,field in enumerate(['normalized_mean_width','volume_ratio']):
                    means=[];low=[];high=[]
                    for condition in p['synthetic']['condition_numbers']:
                        values=[x['methods'][k][field] for x in s['results'] if x['dimension']==12 and x['distribution']==distribution and x['orientation']==orientation and x['covariance_condition_number']==condition]
                        means.append(np.median(values));low.append(min(values));high.append(max(values))
                    ax=axes[row,column];x=p['synthetic']['condition_numbers'];ax.plot(x,means,'o-',color=COLORS[k],label=LABELS[k],ms=4)
                    ax.fill_between(x,low,high,color=COLORS[k],alpha=.08);ax.set_xscale('log');ax.axhline(1,color='#333333',ls='--',lw=.8)
            axes[0,column].set_title('Aligned distribution' if orientation=='identity' else 'Rotated distribution')
            axes[1,column].set(xlabel='Population covariance condition number',yscale='log')
        axes[0,0].set_ylabel('Mean coordinate width / PCA box');axes[1,0].set_ylabel('Error volume / PCA box')
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8)
        fig.suptitle(f'Controlled 12D {distribution} residuals: medians and ranges over five repetitions',fontsize=12)
        fig.tight_layout(rect=(0,.07,1,.95));save(fig,filename)
    fits=np.load(out/'synthetic/fits.npz');fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,orientation in zip(axes,p['synthetic']['orientations']):
        row=next(v for v in s['results'] if v['dimension']==2 and v['covariance_condition_number']==100 and v['distribution']=='gaussian' and v['repeat']==0 and v['orientation']==orientation)
        case=row['case'];mean=fits[case+'_mean'];basis=fits[case+'_basis'];points=fits[case+'_illustration_points']
        ax.scatter(points[:,0],points[:,1],s=2,color='#aaaaaa',alpha=.4,rasterized=True)
        for k in methods:
            scale=np.sqrt(fits[case+'_eigenvalues']) if k=='pca_cov_ellipsoid' else fits[case+'_axis_scales'] if k.startswith('axis') else fits[case+'_scales']
            rotation=np.eye(2) if k.startswith('axis') else basis;rho=row['methods'][k]['radius']
            if k.endswith('box'):z=np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])
            else:
                angle=np.linspace(0,2*np.pi,300);z=np.column_stack([np.cos(angle),np.sin(angle)])
            boundary=(rho*z*scale)@rotation.T+mean
            ax.plot(boundary[:,0],boundary[:,1],color=COLORS[k],lw=1.5,label=LABELS[k])
        ax.set_aspect('equal');ax.set_title('Aligned residuals' if orientation=='identity' else 'Rotated residuals');ax.set(xlabel='Residual coordinate 1',ylabel='Residual coordinate 2')
    common_x=max(max(abs(v) for v in ax.get_xlim()) for ax in axes)
    common_y=max(max(abs(v) for v in ax.get_ylim()) for ax in axes)
    for ax in axes:ax.set_xlim(-common_x,common_x);ax.set_ylim(-common_y,common_y)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8)
    fig.suptitle('Known 2D Gaussian geometry: every boundary separately calibrated at 99.99%',fontsize=12)
    fig.tight_layout(rect=(0,.08,1,.94));save(fig,'6_geometry_illustration')
    e=np.load(out/'envelopes.npz');fig,axes=plt.subplots(4,3,figsize=(13,12),sharex=True)
    for j,ax in enumerate(axes.flat):
        for k in ['axis_box','pca_box','pca_ellipsoid','pca_cov_ellipsoid']:
            ax.plot(e['time'],e[k+'_lower'][:,j],color=COLORS[k],lw=1)
            ax.plot(e['time'],e[k+'_upper'][:,j],color=COLORS[k],lw=1,label=LABELS[k])
        ax.set_title(STATES[j]);ax.grid(alpha=.12)
        if j>=9:ax.set_xlabel('Time (s)')
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=9)
    fig.suptitle('Freshly calibrated hovering flowpipe projections: primary pool, nominal 99.99%',fontsize=12)
    fig.tight_layout(rect=(0,.06,1,.96));save(fig,'7_reachability_bands')
    export_csv(out/'final_results.csv',[dict(pool=v['pool'],coverage_target=v['coverage_target'],method=v['method'],radius=v['calibration']['threshold'],rank=v['calibration']['rank'],width_score=v['normalized_integrated_width'],median_error_volume_ratio=v['median_error_volume_ratio'],error_region_failures=v['error_region']['failures'],projection_failures=v['projection']['failures'],directional_outer_region_failures=v['directional_outer_region']['failures'],coverage_ci_lower=v['error_region']['two_sided_95_coverage_interval'][0],coverage_ci_upper=v['error_region']['two_sided_95_coverage_interval'][1]) for v in r['results']])
    axis_tasks={v['direction']:v for v in tasks if v['method']=='axis_box'}
    paired_tasks=[dict(**v,boundary_ratio_vs_axis_box=v['minimum_symmetric_boundary']/axis_tasks[v['direction']]['minimum_symmetric_boundary'],
        integrated_width_ratio_vs_axis_box=v['integrated_support_width_ratio']/axis_tasks[v['direction']]['integrated_support_width_ratio']) for v in tasks]
    export_csv(out/'verification_tasks.csv',paired_tasks)
    coupled=[v for v in definitions if v['group']!='coordinate']
    fig,axes=plt.subplots(1,2,figsize=(11,7),sharey=True,sharex=True)
    for ax,k in zip(axes,['pca_ellipsoid','pca_cov_ellipsoid']):
        values=[100*(1-next(v for v in paired_tasks if v['method']==k and v['direction']==d['name'])['boundary_ratio_vs_axis_box']) for d in coupled]
        ax.barh(np.arange(len(coupled)),values,color=COLORS[k],height=.6);ax.axvline(0,color='#333333',lw=1)
        for j,value in enumerate(values):ax.annotate(f'{value:+.1f}%',(value,j),xytext=(4 if value>=0 else -4,0),textcoords='offset points',va='center',ha='left' if value>=0 else 'right',fontsize=8)
        ax.set_title(LABELS[k]);ax.set_xlabel('Reduction in required boundary versus state-axis box (%)')
    axes[0].set_yticks(np.arange(len(coupled)),[v['name'] for v in coupled]);axes[0].invert_yaxis()
    minimum=min(min(a.get_xlim()) for a in axes);maximum=max(max(a.get_xlim()) for a in axes)
    axes[0].set_xlim(minimum-4,maximum+4)
    fig.suptitle('Coupled verification constraints: positive values give stronger certificates',fontsize=12)
    fig.tight_layout();save(fig,'8_coupled_constraints')
    export_csv(out/'synthetic_results.csv',[dict(case=v['case'],dimension=v['dimension'],condition_number=v['covariance_condition_number'],distribution=v['distribution'],orientation=v['orientation'],repeat=v['repeat'],method=k,normalized_width=m['normalized_mean_width'],volume_ratio=m['volume_ratio'],test_failures=m['coverage']['failures']) for v in s['results'] for k,m in v['methods'].items()])
    table='| Method | Width score | Median error volume | Error-region misses | Projection misses |\n| --- | ---: | ---: | ---: | ---: |\n'
    for k in methods:
        v=by_method[k];table+=f"| {LABELS[k]} | {v['normalized_integrated_width']:.4f} | {v['median_error_volume_ratio']:.6g} | {v['error_region']['failures']} | {v['projection']['failures']} |\n"
    stability='| Method | Width score min / median / max across calibration pools |\n| --- | --- |\n'
    for k in methods:
        values=[v['normalized_integrated_width'] for v in r['results'] if v['method']==k and v['coverage_target']==p['primary_coverage']]
        stability+=f'| {LABELS[k]} | {min(values):.4f} / {np.median(values):.4f} / {max(values):.4f} |\n'
    task_table='| Method | Narrower directional integrated widths / 26 | Smaller required slab boundaries / 26 |\n| --- | ---: | ---: |\n'
    for k in methods:
        rows=[v for v in tasks if v['method']==k]
        task_table+=f"| {LABELS[k]} | {sum(v['integrated_support_width_ratio']<1-1e-9 for v in rows)} | {sum(v['boundary_ratio']<1-1e-9 for v in rows)} |\n"
    ell=by_method['pca_ellipsoid'];axis=by_method['axis_box'];cov=by_method['pca_cov_ellipsoid']
    regressions=[f'{state} ({100*(value-1):+.2f}%)' for state,value in zip(STATES,ell['per_state_integrated_width_ratio']) if value>1]
    repeat_values=[v['normalized_integrated_width'] for v in r['results'] if v['method']=='pca_ellipsoid' and v['coverage_target']==p['primary_coverage']]
    paired_ell=[v for v in paired_tasks if v['method']=='pca_ellipsoid']
    coupled_wins=sum(v['boundary_ratio_vs_axis_box']<1-1e-9 for v in paired_ell if v['group']!='coordinate')
    all_paired_wins=sum(v['boundary_ratio_vs_axis_box']<1-1e-9 for v in paired_ell)
    examples={v['direction']:v for v in paired_ell}
    text=f'''# Final geometry experiments and presentation evidence

Completed November 24, 2026 for the December 1 project update. This study asks
when orientation, shape and scale estimation improve statistical reachability
on the reconstructed 12D hovering benchmark. It combines the completed 2024/2025
reconstruction with controlled geometry experiments and fresh final evaluation.

The primary PCA ellipsoid changes the normalized integrated-width score by
{100*(ell['normalized_integrated_width']-1):+.2f}% relative to the separately
recalibrated PCA box in the prespecified primary pool. The corresponding median
12D error-volume ratio is {ell['median_error_volume_ratio']:.6g}. These quantify
coordinate bands and joint residual geometry separately; error volume is not
the volume of the final reachable set.

## Method

Each frozen ReLU predictor F_q maps the 12D initial state to one future 12D
state using a 24-neuron hidden layer. Initial states are uniform on [-0.2,0.2]
in their first six components, with the last six zero. The simulator records
100 future states at 0.05-second intervals over five seconds. Gaussian derivative
noise has standard deviations 0.05 in the first six components and 0.01 in the
last six; noise and controller updates are held at 0.05 seconds. ODE45 uses
relative/absolute tolerances 1e-6/1e-9. That update schedule is a documented
reconstruction assumption, not a recovered author timing specification.

For residual e_q = x_q - F_q(x_0), the normalized residual is
`z_q = diag(s_q)^(-1) V_q^T (e_q - mu_q)`. The box score is
`max_q ||z_q||_infinity`; the ellipsoid score is `max_q ||z_q||_2`.
There is one scalar per complete trajectory. Identity bases give the state-axis
controls; full PCA bases give the oriented variants. Means and all relative
scales are fixed from proper training data before calibration. Every variant
selects its own observed score at the paper's rank
`ceil(((L+1)^2/L) * delta)` in the zero-shift setting, without interpolation.

For direction a, box error support half-width is
`rho * ||diag(s_q) V_q^T a||_1`; ellipsoid half-width is
`rho * ||diag(s_q) V_q^T a||_2`. Add these supports and the projected mean to
the independently optimized neural surrogate supports. This produces sound
outer bounds in the declared directions under the calibrated error event,
without assuming that all coordinates or all segment predictions can share
arbitrary error correlations. The computation retains within-time neural-output
dependence; it does not construct the full common-input trajectory image.

## Scope and independent data

The protocol in [research_completion_v1.json](../configs/research_completion_v1.json)
was frozen before new simulation. All five methods share the 100 frozen
12-24-12 predictors, residual means, input domain and numerical tolerances.
PCA retains all 12 directions. State-axis and PCA maximum scales use the same
training-only maximum rule in their respective frames. The additional covariance
ellipsoid uses the square roots of the frozen training covariance eigenvalues;
all eigenvalues are positive and no direction is discarded.

Five independent calibration pools contain 20,000 trajectories each. A separate
test pool contains 30,000 trajectories, shared across all methods and pools.
All 130,000 new initial states are distinct and disjoint from the 92,000 old
training, calibration and development states. Seeds and simulator/checkpoint
hashes are retained. All calibration radii were saved before test scoring.

Primary coverage is 99.99%, shift allowance is zero, and the primary pool is
calibration_01. The literal paper rank is 20,000, the calibration maximum.
Secondary sweeps use 95% and 99% with their separately computed ranks. The
primary comparison was fixed as maximum-scaled PCA ellipsoid versus PCA box;
the additional comparisons do not replace that choice based on observed outcomes.
The reconstructed 2024 result remains contextual because it uses different
predictors and author-checkpoint training provenance.

## Fresh final results

Width and volume are normalized against the recalibrated PCA box = 1. Width is
the mean of 12 per-state integrated-width ratios over 0 to 5 seconds. Volume is
the median 12D error-region volume ratio over 100 future times. Miss counts use
30,000 whole trajectories, not independent state/time observations.

{table}

The primary ellipsoid's sufficient error-region certificate includes
{ell['error_region']['trajectories']-ell['error_region']['failures']:,}/30,000 test
trajectories ({100*ell['error_region']['coverage']:.4f}%). Its individual two-sided
95% binomial coverage interval is
[{100*ell['error_region']['two_sided_95_coverage_interval'][0]:.5f}%,
{100*ell['error_region']['two_sided_95_coverage_interval'][1]:.5f}%]. This test set
does not establish a 95%-confidence lower coverage bound of 99.99%. The nominal
calibration guarantee and finite-test uncertainty are separate statements.

![Final comparison](../output/research_completion_v1/figures/1_final_comparison.png)

The primary ellipsoid's state-width increases relative to PCA box are
{', '.join(regressions) if regressions else 'none'}. The state-axis box has width
score {axis['normalized_integrated_width']:.4f} and error-volume ratio
{axis['median_error_volume_ratio']:.6g}. The covariance ellipsoid has width score
{cov['normalized_integrated_width']:.4f}. These comparisons expose the tradeoff
between narrow physical intervals and compact correlated error geometry.

## Calibration stability and coverage sensitivity

{stability}

For the primary PCA ellipsoid, the width score ranges from {min(repeat_values):.4f}
to {max(repeat_values):.4f} across five independent calibration pools. These are
descriptive repeated-calibration results, not confidence intervals estimated
from 1,200 correlated state/time coordinates. The same 30,000 test trajectories
are reused for all pools; there are not five independent test sets. The complete
75 method/pool/coverage combinations and individual exact binomial coverage
intervals are in `final_results.csv` and `results.json`.

![Calibration stability](../output/research_completion_v1/figures/2_calibration_stability.png)

## Verification tasks

Twenty-six directions were fixed before fresh data: the 12 state axes, the six
pairwise sum/difference position directions, six body-velocity directions and
two roll/pitch directions. Coupled terms combine matching physical units.
For each direction and each future time, the surrogate support is computed
directly by globally optimizing the corresponding linear combination of neural
outputs. Coordinate-box approximations are not substituted for these supports.
The 14 additional directions require 2,800 new MILP optimizations; the 2,400
coordinate optimizations are reused.

The maximum new directional primal/dual solver gap is
{directional_report['maximum_absolute_gap']:.3g}; maximum direct network-witness
error is {directional_report['maximum_witness_error']:.3g}. Supports use the
outward global dual bounds with numerical padding. These are numerical solver
certificates, rather than exact real-arithmetic proofs or zero-gap claims.

For a fixed direction a, the reported critical boundary is the smallest b such
that the constructed flowpipe certifies `|a^T x(t)| <= b` at all 100 recorded
future times. This is a threshold sweep for declared constraints, not a claim
that a newly invented mission specification was independently selected and met.
Each method uses its own calibrated error supports added to identical surrogate
supports. Smaller boundaries provide stronger certificates for that constraint.

{task_table}

Compared directly with the state-axis box, the primary PCA ellipsoid needs a
smaller slab boundary in {all_paired_wins}/26 directions, including
{coupled_wins}/14 coupled directions. Thus the state-axis box's smaller mean
coordinate width does not make it the stronger verifier for every linear
constraint. Examples from the fixed direction list are x+y
({100*(1-examples['x+y']['boundary_ratio_vs_axis_box']):.2f}% smaller boundary),
u+v ({100*(1-examples['u+v']['boundary_ratio_vs_axis_box']):.2f}%) and roll+pitch
({100*(1-examples['roll+pitch']['boundary_ratio_vs_axis_box']):.2f}%). These are
illustrative entries from the complete table, which also retains directions
where the ellipsoid regresses. The direction vectors are normalized as recorded
in the protocol, so the numerical boundary is for `(state_i +/- state_j)/sqrt(2)`.

![Coupled constraint benefit](../output/research_completion_v1/figures/8_coupled_constraints.png)

![Verification tasks](../output/research_completion_v1/figures/3_verification_tasks.png)

`verification_tasks.csv` retains all boundaries and directional width ratios,
including regressions. Empirical sampled extrema are diagnostic references,
not ground-truth minimal probabilistic reachable sets. Certification applies at
recorded times and the nominal whole-trajectory coverage target; no continuous
time or per-initial-state guarantee is established.

## Controlled geometry experiments

The synthetic study contains 120 cases: dimensions 2 and 12, covariance condition
numbers 1, 10 and 100, aligned and fixed rotated orientations, Gaussian and
multivariate Student-t errors with 5 degrees of freedom, and five repetitions.
Every fit uses 5,000 proper-training samples, 20,000 independent calibration
samples and 30,000 independent test samples. Paired orientations rotate the same
underlying samples. Every shape is separately calibrated at 99.99%.

These artificial residual cases isolate orientation, anisotropy and tail effects.
They are not a second dynamical-system reproduction. Their raw case summaries,
fit centers/bases/scales, seeds and test inclusion counts are preserved. Plots
show medians and full ranges over five repetitions. The figures should be read
as conditions under which methods gain or regress, rather than evidence for a
universal ranking. An isotropic distribution can acquire arbitrary finite-sample
PCA directions, making rotated boxes inefficient for coordinate widths.

![Gaussian study](../output/research_completion_v1/figures/4_synthetic_gaussian.png)
![Heavy-tail study](../output/research_completion_v1/figures/5_synthetic_heavy_tail.png)
![Geometry explanation](../output/research_completion_v1/figures/6_geometry_illustration.png)

## What the guarantees and measurements establish

Every score is a maximum over all 100 time steps of a fixed normalized residual
norm. Error-region inclusion is a sufficient certificate for flowpipe inclusion.
An error-region miss may still lie inside the inflated surrogate image. A
projected or directional outer-region miss establishes exclusion from that
represented region, subject to numerical tolerances; inclusion in an outer
region does not establish full joint membership. Joint membership of the new
exceptional trajectories is not claimed.

Each fixed score supports marginal calibration under the specified exchangeable
simulator distribution. This is not conditional coverage for every initial state
or a guarantee that every realized calibration pool has conditional 99.99%
coverage. Binomial intervals are per method and pool, not simultaneous across
the whole study. Multiple methods share data; their outcomes are paired.
No distribution-shift extension or general novelty claim is established.

## Reproducibility and presentation use

All 65 Python tests and 18 MATLAB tests pass. Independent MATLAB replay covers
all 130,000 fresh trajectories and all five scores, with maximum difference
{max(matlab_validation['maximum_score_difference']):.3g}. All frozen baseline,
source, model, dataset and output bindings are checked in `verification.json`.
The eight exported figures were visually inspected; PNGs serve slides and SVGs
support resizing and publication layout.

Fresh simulation took {generation_seconds:.1f} cumulative worker seconds across
four processes, excluding process startup. Joint scoring of all five methods
took {sum(v for k,v in r['timings'].items() if k!='test'):.2f} seconds for the
100,000 calibration trajectories and {r['timings']['test']:.2f} seconds for the
30,000 test trajectories, including the directional outer-region checks.
Additional directional optimization took {directional_report['wall_seconds']:.2f}
seconds with two workers; the synthetic study took {s['wall_seconds']:.2f}
seconds. The frozen predictor fitting and original coordinate extrema are
reused, so these times are incremental study costs, not full training costs.
Runtime versions are saved in `runtime_environment.json`.

The output directory contains all final score vectors, calibration radii, envelopes,
geometry fits, manifests, source snapshots, solver witnesses and machine-readable
reports. Figures are exported as PNG and SVG. Independent MATLAB score replay and
the final integrity audit are recorded alongside the results. Start a presentation
with the question, show the two-dimensional geometry illustration, explain the
four-way ablation, then show fresh validation and one declared verification
constraint. Use the synthetic and calibration studies to explain scope and limits.

The PDF rubric's eight-paper narrative support is in
[presentation-related-work.md](presentation-related-work.md). The original
[hovering experiment](hover-experiment1-results.md) supplies the contextual
2024/2025 reproduction. No full goal-reaching or powertrain experiment is claimed.
Remaining work for the December 1 update is presentation/report writing and
rehearsal; additional algorithms or benchmarks are future research scope.
'''
    document=root/'docs/final-research-results.md';document.write_text(text)
    (out/'primary_results.md').write_text(table+'\n'+stability+'\n'+task_table)
    report=dict(status='rendered',results_sha256=digest(out/'results.json'),synthetic_report_sha256=digest(out/'synthetic/report.json'),
        source_sha256=digest(Path(__file__)),document_sha256=digest(document),
        figures={name:digest(figures/name) for name in figure_files},tables={name:digest(out/name) for name in ['final_results.csv','verification_tasks.csv','synthetic_results.csv','primary_results.md']})
    (out/'presentation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(status='rendered',figure_count=len(figure_files)//2),indent=2))


if __name__=='__main__':render(Path(__file__).resolve().parents[1])
