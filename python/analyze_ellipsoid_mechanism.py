"""Attribute the frozen ellipsoid pilot's size changes to exact support geometry."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ddreach_baseline import digest


def analyze(root):
    root=Path(root).resolve();pilot=root/'output/extensions/ellipsoid_pilot_v1'
    out=pilot/'mechanism';out.mkdir(exist_ok=True)
    report=json.loads((pilot/'report.json').read_text())
    config=json.loads((pilot/'config.json').read_text())
    for name,expected in config['frozen_inputs'].items():
        if digest(root/name)!=expected:raise ValueError('Changed frozen input')
    if digest(pilot/'envelopes.npz')!=report['files']['envelopes.npz']:
        raise ValueError('Changed pilot envelopes')
    g=np.load(root/'output/pca/hover_family_v2/geometry.npz')
    raw=np.load(root/'output/reachability/hover_family_v2_exact_milp/bounds.npz')
    envelopes=np.load(pilot/'envelopes.npz')
    qb=report['box_calibration']['threshold'];qe=report['ellipsoid_calibration']['threshold']
    factor=qe/qb
    generators=g['basis']*g['omega'][:,None,:]
    l1=np.abs(generators).sum(axis=2);l2=np.sqrt((generators**2).sum(axis=2))
    effective=(l1/l2)**2
    support_ratio=factor*l2/l1
    surrogate_width=raw['upper']-raw['lower']
    box_error_width=np.vstack([np.zeros(12),2*qb*l1])
    ellipsoid_error_width=np.vstack([np.zeros(12),2*qe*l2])
    box_width=envelopes['box_upper']-envelopes['box_lower']
    ellipse_width=envelopes['ellipsoid_upper']-envelopes['ellipsoid_lower']
    np.testing.assert_allclose(box_width,surrogate_width+box_error_width,atol=1e-12,rtol=0)
    np.testing.assert_allclose(ellipse_width,surrogate_width+ellipsoid_error_width,atol=1e-12,rtol=0)
    fraction=box_error_width[1:]/box_width[1:]
    predicted_full_ratio=1-fraction*(1-support_ratio)
    actual_full_ratio=ellipse_width[1:]/box_width[1:]
    discrepancy=float(np.max(abs(predicted_full_ratio-actual_full_ratio)))
    assert discrepancy<1e-12
    assert np.array_equal(support_ratio<1,actual_full_ratio<1)
    times=envelopes['time']
    original=np.trapezoid(box_width,times,axis=0)
    surrogate_share=np.trapezoid(surrogate_width,times,axis=0)/original
    old_error_share=np.trapezoid(box_error_width,times,axis=0)/original
    new_error_share=np.trapezoid(ellipsoid_error_width,times,axis=0)/original
    integrated=surrogate_share+new_error_share
    assert abs(float(integrated.mean())-report['primary_normalized_integrated_width'])<1e-12
    unit_ball_to_cube=math.pi**6/math.gamma(7)/2**12
    radius_volume_factor=factor**12
    assert abs(unit_ball_to_cube*radius_volume_factor-report['calibrated_error_volume_ratio'])<1e-12
    names=list(report['per_state_integrated_width_ratio'])
    rows=[]
    for j,name in enumerate(names):
        rows.append(dict(state=name,median_effective_principal_contributions=float(np.median(effective[:,j])),
            original_surrogate_width_share=float(surrogate_share[j]),original_error_width_share=float(old_error_share[j]),
            integrated_error_width_ratio=float(new_error_share[j]/old_error_share[j]),
            final_integrated_width_ratio=float(integrated[j])))
    fig,axes=plt.subplots(1,2,figsize=(13,6),gridspec_kw={'width_ratios':[1.05,1]})
    curve=np.linspace(1,max(6.5,float(effective.max())*1.05),300)
    axes[0].plot(curve,factor/np.sqrt(curve),color='#444444',lw=1.4,label=r'Predicted ratio: $1.293/\sqrt{n}$')
    for columns,color,label in [([6,7,9,10],'#204be0','roll, pitch, p, q'),([5,8],'#d17b00','w, yaw'),([0,1,2,3,4,11],'#669966','other states')]:
        axes[0].scatter(effective[:,columns].ravel(),support_ratio[:,columns].ravel(),s=12,alpha=.35,color=color,label=label)
    axes[0].axhline(1,color='#777777',ls='--',lw=1)
    axes[0].axvline(factor**2,color='#777777',ls=':',lw=1)
    axes[0].set(xlabel='Effective number of principal contributions',ylabel='Ellipsoid / box error half-width',
        title='Why the error projection changes',ylim=(.4,1.4))
    axes[0].text(.97,.96,'Below 1 = narrower\nCutoff: 1.67 contributions',transform=axes[0].transAxes,
        ha='right',va='top',fontsize=10)
    axes[0].legend(loc='lower left',fontsize=8.5);axes[0].grid(alpha=.15)
    order=np.arange(12)
    axes[1].barh(order,surrogate_share,color='#a6a6a6',label='Surrogate part (unchanged)')
    axes[1].barh(order,new_error_share,left=surrogate_share,color='#d69b43',label='Ellipsoid error part')
    axes[1].set_yticks(order,names);axes[1].invert_yaxis()
    axes[1].axvline(1,color='#204be0',ls='--',lw=1.2,label='Original box total')
    for j,value in enumerate(integrated):axes[1].text(value+.015,j,f'{value:.3f}',va='center',fontsize=8.5)
    axes[1].set(xlim=(0,1.25),xlabel='Fraction of original integrated bound width',title='Why the final width changes less')
    axes[1].set_ylim(11.7,-2.5)
    axes[1].legend(loc='upper left',fontsize=8)
    fig.suptitle('Ellipsoid pilot: geometry explains every width change',fontsize=14)
    fig.tight_layout(rect=(0,.035,1,.95))
    fig.text(.5,.015,'Existing development run; predictors, PCA geometry and surrogate ranges are unchanged.',ha='center',fontsize=9,color='#555555')
    figure=out/'attribution.png';fig.savefig(figure,dpi=170);plt.close(fig)
    result=dict(status='verified_geometry_attribution',stage='development_only',radius_ratio=factor,
        effective_contribution_cutoff=factor**2,unit_12_ball_to_cube_volume_ratio=unit_ball_to_cube,
        radius_increase_volume_factor=radius_volume_factor,final_error_volume_ratio=unit_ball_to_cube*radius_volume_factor,
        normalized_box_corner_l2_norm=math.sqrt(12)*qb,largest_calibration_l2_norm=qe,
        width_identity_max_error=discrepancy,directions_with_tighter_error_support=int((support_ratio<1).sum()),
        state_attribution=rows,source_sha256=digest(Path(__file__)),pilot_report_sha256=digest(pilot/'report.json'),
        figure_sha256=digest(figure))
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    table='| State | Original width from error | Ellipsoid/box error width | Ellipsoid/box final width |\n| --- | --- | --- | --- |\n'
    for row in rows:
        table+=f"| {row['state']} | {100*row['original_error_width_share']:.1f}% | {row['integrated_error_width_ratio']:.4f} | {row['final_integrated_width_ratio']:.4f} |\n"
    text=f'''# Why the ellipsoid pilot changes the region size

Analysis of the frozen development pilot. No models, shapes, radii or datasets
were changed. The identity below reproduces all 1,200 measured coordinate-width
ratios with maximum absolute error {discrepancy:.3g}.

## The actual geometric change

In normalized principal coordinates z, the box permits each component independently
up to +/- {qb:.6f}. The ellipsoid constrains the combined Euclidean length to
{qe:.6f}. Thus the new set cuts off many combinations where several components
are large at once, while allowing a larger error along a single principal axis.
The sets are not nested, and they miss different development trajectories.

The calibrated radius increases by {100*(factor-1):.2f}%. The width improvement
therefore comes from shape, not from using a smaller calibrated scalar.

For a physical direction a, set `g = diag(omega) V^T a`. The centered error
half-widths are

```
h_box = rho_box * sum_j abs(g_j)
h_ellipsoid = rho_ellipsoid * sqrt(sum_j g_j^2)
```

The box maximizer sets every contributing principal component to its favorable
limit at once. The ellipsoid maximizer must share a combined-error budget among
them; Cauchy-Schwarz gives the square-root expression exactly. Define the
descriptive effective contribution count `n=(||g||_1/||g||_2)^2`. This is not the
number of retained PCs or an explained-variance statistic; all 12 PCs are retained.
The error-width ratio is exactly `{factor:.6f}/sqrt(n)`. Here it is smaller than
one if n exceeds {factor**2:.6f}.

Roll/pitch and their rates typically mix about five effective principal
contributions, so their error supports shrink substantially. w and yaw have
roughly one to one-and-a-half effective contributions; the larger radius often
wins, causing a wider error projection. The graph shows all measured directions
on the predicted curve.

## Why final bound improvements differ by state

The final coordinate width is `surrogate_width + 2*error_half_width`. The surrogate
term is identical in both methods. At every coordinate/time the exact identity is

```
new_width/old_width = 1 - f*(1 - h_ellipsoid/h_box)
f = 2*h_box / old_width
```

The following table uses integrated widths over the full horizon, consistently
with the primary metric. It does not mix pointwise medians with integrals.

{table}

For x, the error part accounts for only 38.6% of integrated original width.
Reducing that part by 12.3% therefore reduces total width by about 4.76%.
For roll, the error part accounts for 98.2%; a 42.7% error-width reduction therefore
gives about a 42.0% final-width reduction. w and yaw increase rather than improve.

![Geometry and attribution](../output/extensions/ellipsoid_pilot_v1/mechanism/attribution.png)

## Why the 12D volume ratio is much more dramatic

Because centers, bases and scales are identical, the volume ratio simplifies to

```
Vol(ellipsoid)/Vol(box) = [Vol(unit 12-ball)/2^12] * (rho_ellipsoid/rho_box)^12
                       = {unit_ball_to_cube:.9f} * {radius_volume_factor:.6f}
                       = {unit_ball_to_cube*radius_volume_factor:.9f}
```

The unit-ball-versus-cube geometry removes most high-dimensional corner volume.
Recalibration increases volume by a factor of {radius_volume_factor:.2f}, but the
result is still about 141 times smaller than the box's error volume. This is not
a 141-fold reduction in final flowpipe volume, which has not been computed.

Every normalized box corner has L2 length {math.sqrt(12)*qb:.6f}, whereas the largest
observed calibration L2 length is {qe:.6f}. That explains why this particular
calibration pool permits a much smaller combined-error budget than the box's
corners. It does not prove that the discarded combinations are impossible or
that the radius ratio will remain stable on new calibration draws.

## What to do next

Candidate A now has an exact mechanistic explanation for this run. The unresolved
question is statistical stability of the calibrated-radius ratio and coverage,
not an unexplained change inside the neural predictor. Freeze the shape-only
candidate and evaluate it with fresh paired calibration/testing, ideally checking
several independent calibration pools. Keep the w/yaw regressions visible.

Candidate B addresses a different issue: variation of residual bias/spread with
initial state. A training/development-only heterogeneity diagnostic should justify
it before implementing localized geometry. Its effect should be evaluated
separately, preserving the existing shape-only comparison.
'''
    doc=root/'docs/ellipsoid-mechanism-analysis.md';doc.write_text(text)
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    analyze(Path(__file__).resolve().parents[1])
