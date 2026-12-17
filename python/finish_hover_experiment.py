"""Assemble frozen Experiment 1 results, comparison plots, and quantitative metrics."""
import hashlib
import json
import os
from pathlib import Path

for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from residual_geometry import ResidualGeometry,projection_area
from ddreach_baseline import read_chunk
from evaluate_hover_experiment import coverage_summary


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finish(root):
    root=Path(root).resolve()
    out=root/'output/experiment1';out.mkdir(exist_ok=True)
    exact=root/'output/reachability/hover_family_v2_exact_milp'
    old=root/'output/reachability/hover_family_v2_training'
    baseline=root/'output/baseline/ddreach_author_checkpoint'
    evaluation=root/'output/evaluation/hover_experiment1_v1'
    pca=root/'output/pca/hover_family_v2'
    calibration=root/'output/calibration/hover_family_v2_delta_0.9999_tau_0'
    er=json.loads((exact/'report.json').read_text());br=json.loads((baseline/'reachability/report.json').read_text())
    cr=json.loads((calibration/'report.json').read_text());vr=json.loads((evaluation/'report.json').read_text())
    pc=json.loads((evaluation/'pca_membership_certificates.json').read_text())
    bc=json.loads((evaluation/'baseline_membership_certificates.json').read_text())
    if (er['status']!='complete' or br['status']!='complete' or er['model_count']!=100
            or br['input_partition_count']!=64 or er['bounds_sha256']!=digest(exact/'bounds.npz')
            or br['bounds_sha256']!=digest(baseline/'reachability/bounds.mat')
            or vr['calibration_report_sha256']!=digest(calibration/'report.json')
            or vr['family_manifest_sha256']!=er['family_manifest_sha256']):
        raise ValueError('Incomplete or inconsistent experiment artifacts')
    for record in er['segment_files']:
        if digest(exact/record)!=er['segment_files'][record]:
            raise ValueError('Corrupted exact-optimization record')
    g=np.load(pca/'geometry.npz');raw=np.load(exact/'bounds.npz')
    braw=loadmat(baseline/'reachability/bounds.mat');araw=loadmat(old/'bounds.mat')
    bcal=np.load(baseline/'calibration.npz')
    times=raw['time'];pca_lo=raw['lower'].copy();pca_hi=raw['upper'].copy()
    approx_lo,approx_hi=araw['lower'].T.copy(),araw['upper'].T.copy()
    half=cr['pca']['threshold']*np.einsum('qij,qj->qi',abs(g['basis']),g['omega'])
    pca_lo[1:]+=g['mean']-half;pca_hi[1:]+=g['mean']+half
    approx_lo[1:]+=g['mean']-half;approx_hi[1:]+=g['mean']+half
    base_lo,base_hi=braw['lower'].T.copy(),braw['upper'].T.copy()
    base_half=bcal['radius']*bcal['scales']
    base_lo[1:]-=base_half;base_hi[1:]+=base_half
    if np.max(araw['lower'].T-raw['lower'])>1e-6 or np.max(raw['upper']-araw['upper'].T)>1e-6:
        raise ValueError('Exact neural extrema exceed the saved NNV relaxation')
    training=np.load(old/'training_envelopes.npz')
    lower,upper,quantiles=[training[k] for k in ['empirical_lower','empirical_upper','empirical_quantiles']]
    figures=[]
    for zoom in [False,True]:
        fig,axes=plt.subplots(3,4,figsize=(15.5,9),sharex=True)
        limits=np.array([[-3,3],[-3,3],[-.5,2],[-1.5,1.5],[-2,2],[-3,1]]+[[-.15,.15]]*6)
        for s,ax in enumerate(axes.flat):
            ax.fill_between(times,lower[:,s],upper[:,s],color='#e2efe0',label='Training range')
            ax.fill_between(times,quantiles[0,:,s],quantiles[4,:,s],color='#b8dcb8',label='90% training band')
            ax.fill_between(times,quantiles[1,:,s],quantiles[3,:,s],color='#91c391',label='50% training band')
            ax.plot(times,quantiles[2,:,s],color='#669966',lw=.8)
            ax.plot(times,base_lo[:,s],color='#e02020',lw=1.1,label='2024 DDReach: author checkpoint')
            ax.plot(times,base_hi[:,s],color='#e02020',lw=1.1)
            ax.plot(times,pca_lo[:,s],color='#204be0',lw=1.15,label='PCA-DDReach: exact output bounds')
            ax.plot(times,pca_hi[:,s],color='#204be0',lw=1.15)
            lo=min(lower[:,s].min(),base_lo[:,s].min(),pca_lo[:,s].min())
            hi=max(upper[:,s].max(),base_hi[:,s].max(),pca_hi[:,s].max())
            margin=max((hi-lo)*.04,1e-5);lo-=margin;hi+=margin
            if not zoom:lo=min(lo,limits[s,0]);hi=max(hi,limits[s,1])
            ax.set(xlim=(0,5),ylim=(lo,hi),title=f'$x_{{{s+1}}}$',xlabel='Time (seconds)')
            ax.set_xticks(np.arange(6));ax.tick_params(labelbottom=True,labelsize=8);ax.grid(alpha=.15)
        handles,labels=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=5,fontsize=8,bbox_to_anchor=(.5,.003))
        fig.suptitle('Hovering quadcopter: reconstructed PCA-DDReach vs. 2024 DDReach\n'
            'Target coverage 99.99%; 42,000 training, 20,000 calibration, 30,000 independent evaluation trajectories.',fontsize=12)
        fig.tight_layout(rect=(0,.035,1,.94))
        path=root/'output/figures'/('hover_experiment1_comparison'+('_zoom' if zoom else '')+'.png')
        fig.savefig(path,dpi=160);plt.close(fig);figures.append(dict(file=str(path.relative_to(root)),sha256=digest(path)))
    widths,base_widths=pca_hi[1:]-pca_lo[1:],base_hi[1:]-base_lo[1:]
    ratios=widths/base_widths
    volumes=np.exp(np.log(cr['pca']['threshold']*g['omega']).sum(1)-np.log(base_half).sum(1))
    area_ratios={}
    for name,pair in [('position_xy',[0,1]),('roll_rollrate',[6,9]),('pitch_pitchrate',[7,10])]:
        areas=[]
        for q in range(100):
            geometry=ResidualGeometry(g['mean'][q],g['basis'][q],g['eigenvalues'][q],g['omega'][q])
            areas.append(projection_area(geometry,pair,cr['pca']['threshold'])/(4*base_half[q,pair[0]]*base_half[q,pair[1]]))
        area_ratios[name]=dict(median=float(np.median(areas)),time_5=float(areas[-1]))
    per_state=np.trapezoid(pca_hi-pca_lo,times,axis=0)/np.trapezoid(base_hi-base_lo,times,axis=0)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    axes[0].semilogy(times[1:],volumes,color='#204be0',lw=1.7)
    axes[0].axhline(1,color='#666666',ls='--',lw=1)
    axes[0].set(xlabel='Time (seconds)',ylabel='PCA / 2024 error-set volume',title='12D calibrated error volume')
    axes[0].grid(alpha=.2)
    names=['x','y','z','u','v','w','roll','pitch','yaw','p','q','r']
    axes[1].barh(names[::-1],per_state[::-1],color='#6681d9')
    axes[1].axvline(1,color='#e02020',ls='--',lw=1)
    axes[1].set(xlabel='PCA / 2024 integrated width',title='Final flowpipe coordinate projections')
    fig.tight_layout()
    path=root/'output/figures/hover_experiment1_tightness.png'
    fig.savefig(path,dpi=170);plt.close(fig);figures.append(dict(file=str(path.relative_to(root)),sha256=digest(path)))
    dataset=root/'data/generated/hover_exp1_evaluation_v1'
    manifest=json.loads((dataset/'manifest.json').read_text())
    projected={name:[] for name in ['pca_exact','pca_approx','baseline_2024']}
    for record in manifest['chunks']:
        x,y=read_chunk(dataset,record);states=np.concatenate([x[:,None],y],axis=1)
        for name,lo,hi in [('pca_exact',pca_lo,pca_hi),('pca_approx',approx_lo,approx_hi),('baseline_2024',base_lo,base_hi)]:
            projected[name].append(((states>=lo-1e-8)&(states<=hi+1e-8)).all(axis=(1,2)))
    projection_coverage={name:coverage_summary(np.concatenate(items)) for name,items in projected.items()}
    pca_included=np.ones(30000,dtype=bool)
    for certificate in pc['certificates']:
        pca_included[certificate['trajectory_index']]=certificate['included']
    base_included=np.ones(30000,dtype=bool)
    for certificate in bc['certificates']:
        base_included[int(certificate['trajectory_index'])]=certificate['included']
    np.savez_compressed(out/'envelopes.npz',time=times,pca_lower=pca_lo,pca_upper=pca_hi,
        baseline_lower=base_lo,baseline_upper=base_hi,approx_pca_lower=approx_lo,approx_pca_upper=approx_hi,
        coordinate_width_ratios=ratios,error_volume_ratios=volumes)
    metrics=dict(status='complete_reconstructed_hover_experiment',experiment=1,evaluation_count=30000,
        pca_residual_region=vr['pca_error_region'],baseline_residual_region=vr['baseline_error_region'],
        pca_full_flowpipe=coverage_summary(pca_included),baseline_full_flowpipe=coverage_summary(base_included),
        projected_trajectory_coverage=projection_coverage,
        pca_to_baseline_coordinate_width_ratio=dict(min=float(ratios.min()),median=float(np.median(ratios)),max=float(ratios.max()),
            narrower_coordinates=int((ratios<1).sum()),total_coordinates=1200,integrated_ratio_by_state=dict(zip(names,map(float,per_state)))),
        calibrated_error_volume_ratio=dict(min=float(volumes.min()),median=float(np.median(volumes)),max=float(volumes.max()),
            smaller_time_steps=int((volumes<1).sum()),time_5=float(volumes[-1])),error_projection_area_ratios=area_ratios,
        exact_to_approx_pca_width_ratio_median=float(np.median(widths/(approx_hi[1:]-approx_lo[1:]))),
        pca_exact_optimization_wall_seconds=er['wall_seconds'],pca_exact_optimization_cumulative_model_seconds=er['cumulative_model_seconds'],
        pca_exact_solver_gap=er['max_absolute_solver_gap'],baseline_reachability_cumulative_seconds=br['partition_runtime_seconds_sum'],
        baseline_training='author checkpoint reused; training not rerun',
        deviations=['reconstructed 0.05-second controller/noise schedule','2024 quantile loss adapted per PCA segment',
            'exact MILP output extrema instead of explicit NNV exact-star union',
            '2024 author checkpoint reused with unknown original data; local fine-grid interpolation and scale conventions documented'],
        figures=figures,sources={name:digest(root/'python'/name) for name in ['finish_hover_experiment.py','certify_hover_exceptions.py']},
        inputs={str(path.relative_to(root)):digest(path) for path in [exact/'report.json',baseline/'report.json',baseline/'reachability/report.json',
            evaluation/'report.json',evaluation/'pca_membership_certificates.json',evaluation/'baseline_membership_certificates.json',calibration/'report.json']},
        envelopes_sha256=digest(out/'envelopes.npz'))
    (out/'results.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    print(json.dumps(metrics,indent=2))
    return metrics


if __name__=='__main__':
    finish(Path(__file__).resolve().parents[1])
