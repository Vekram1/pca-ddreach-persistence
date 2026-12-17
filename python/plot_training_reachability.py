"""Overlay NNV plus training-fitted residual bounds on the 42,000 trajectories."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[name] = '1'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from family_training import load_training_family
from residual_geometry import ResidualGeometry, projection_bounds


def inflate_coordinate_bounds(lower,upper,geometry,radius=1.):
    """Exact coordinate supports of a surrogate set plus a residual PCA box."""
    lower,upper = np.asarray(lower),np.asarray(upper)
    if lower.shape!=geometry.mean.shape or upper.shape!=lower.shape or not np.isfinite([lower,upper]).all() or np.any(lower>upper):
        raise ValueError('Invalid surrogate coordinate bounds')
    error_lower,error_upper = projection_bounds(geometry,np.eye(len(lower)),radius)
    return lower+error_lower,upper+error_upper


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reachsets',type=Path,default=root/'output/reachability/hover_family_v2_training')
    args = parser.parse_args()
    out = args.reachsets
    pca = root/'output/pca/hover_family_v2'
    family = root/'output/training/hover_family_v2'
    data = root/'data/generated/hover_exp1_v1'
    reach = json.loads((out/'report.json').read_text())
    geometry_manifest = json.loads((pca/'manifest.json').read_text())
    if (reach['status']!='complete' or reach['model_count']!=100
            or reach['family_manifest_sha256']!=digest(family/'manifest.json')
            or reach['geometry_manifest_sha256']!=digest(pca/'manifest.json')
            or reach['bounds_sha256']!=digest(out/'bounds.mat')
            or geometry_manifest['files']['geometry.npz']!=digest(pca/'geometry.npz')
            or geometry_manifest['dataset_manifest_sha256']!=digest(data/'manifest.json')):
        raise ValueError('Reachability, model, geometry, or dataset provenance mismatch')
    g = np.load(pca/'geometry.npz')
    raw = loadmat(out/'bounds.mat')
    lower,upper = raw['lower'].T,raw['upper'].T
    times = raw['time'].ravel()
    pca_lower,pca_upper = lower.copy(),upper.copy()
    axis_lower,axis_upper = lower.copy(),upper.copy()
    for q in range(100):
        geometry = ResidualGeometry(g['mean'][q],g['basis'][q],g['eigenvalues'][q],g['omega'][q])
        pca_lower[q+1],pca_upper[q+1] = inflate_coordinate_bounds(lower[q+1],upper[q+1],geometry)
        axis_lower[q+1] -= g['origin_axis_scale'][q]
        axis_upper[q+1] += g['origin_axis_scale'][q]
    print('Loading the 42,000 training trajectories for empirical plot bands...',flush=True)
    x,targets,files = load_training_family(data)
    states = np.concatenate([x[:,None,:],targets],axis=1)
    if len(states)!=42000:
        raise ValueError('Expected the complete 42,000-trajectory training pool')
    empirical_lower,empirical_upper = states.min(0),states.max(0)
    quantiles = np.quantile(states,[.05,.25,.5,.75,.95],axis=0)
    pca_violation = max(0.,float(np.max(pca_lower-empirical_lower)),float(np.max(empirical_upper-pca_upper)))
    axis_violation = max(0.,float(np.max(axis_lower-empirical_lower)),float(np.max(empirical_upper-axis_upper)))
    if max(pca_violation,axis_violation)>1e-9:
        raise RuntimeError('A training trajectory exceeds the fitted coordinate envelope')
    np.savez_compressed(out/'training_envelopes.npz',time=times,
        surrogate_lower=lower,surrogate_upper=upper,pca_lower=pca_lower,pca_upper=pca_upper,
        axis_lower=axis_lower,axis_upper=axis_upper,empirical_lower=empirical_lower,
        empirical_upper=empirical_upper,empirical_quantiles=quantiles,quantile_levels=[.05,.25,.5,.75,.95])
    plot_folder = root/'output/figures'
    plot_folder.mkdir(exist_ok=True)
    paper_limits = np.array([[-3,3],[-3,3],[-.5,2],[-1.5,1.5],[-2,2],[-3,1]]+[[-.15,.15]]*6)
    figures = []
    for zoom in [False,True]:
        fig,axes = plt.subplots(3,4,figsize=(15.5,9),sharex=True)
        for s,ax in enumerate(axes.flat):
            ax.fill_between(times,empirical_lower[:,s],empirical_upper[:,s],color='#e2efe0',label='Training range')
            ax.fill_between(times,quantiles[0,:,s],quantiles[4,:,s],color='#b8dcb8',label='90% training band')
            ax.fill_between(times,quantiles[1,:,s],quantiles[3,:,s],color='#91c391',label='50% training band')
            ax.plot(times,quantiles[2,:,s],color='#669966',linewidth=.8)
            ax.plot(times,axis_lower[:,s],color='#e02020',linewidth=1.05,label='NNV + axis-error box')
            ax.plot(times,axis_upper[:,s],color='#e02020',linewidth=1.05)
            ax.plot(times,pca_lower[:,s],color='#204be0',linewidth=1.15,label='NNV + PCA error box')
            ax.plot(times,pca_upper[:,s],color='#204be0',linewidth=1.15)
            low = min(pca_lower[:,s].min(),axis_lower[:,s].min(),empirical_lower[:,s].min())
            high = max(pca_upper[:,s].max(),axis_upper[:,s].max(),empirical_upper[:,s].max())
            margin = max((high-low)*.045,1e-5)
            if not zoom:
                low,high = min(low-margin,paper_limits[s,0]),max(high+margin,paper_limits[s,1])
            else:
                low,high = low-margin,high+margin
            ax.set(xlim=(0,5),ylim=(low,high),title=f'$x_{{{s+1}}}$',xlabel='Time (seconds)')
            ax.set_xticks(np.arange(6)); ax.tick_params(labelbottom=True,labelsize=8)
            ax.grid(alpha=.15)
            if zoom and high-low<.05:
                ax.ticklabel_format(style='sci',scilimits=(-2,2),axis='y')
        handles,labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=5,fontsize=9,bbox_to_anchor=(.5,.003))
        fig.suptitle('42,000 training trajectories with training-fitted reachability envelopes\n'
            'Radius 1; blue: PCA errors; red: unrotated-error ablation on the same NNV surrogate sets. No conformal calibration.',fontsize=12)
        fig.tight_layout(rect=(0,.035,1,.94))
        name = 'hover_training_42000_pca_error_bounds'+('_zoom' if zoom else '')+'.png'
        fig.savefig(plot_folder/name,dpi=160); plt.close(fig)
        figures.append(str((plot_folder/name).relative_to(root)))
    widths = (pca_upper[1:]-pca_lower[1:])/(axis_upper[1:]-axis_lower[1:])
    report = dict(status='training_fitted_projection_envelopes',training_count=42000,
        training_files=files,calibration_accessed=False,residual_radius=1,
        coverage_probability_claim=None,axis_comparison='same-surrogate training-error ablation; not the full 2024 DDReach baseline',
        surrogate_method=reach['method'],input_partition_count=reach['input_partition_count'],
        pca_max_training_coordinate_violation=pca_violation,axis_max_training_coordinate_violation=axis_violation,
        all_training_coordinate_projections_enclosed=True,
        pca_to_axis_full_width_ratio_min=float(widths.min()),
        pca_to_axis_full_width_ratio_median=float(np.median(widths)),
        pca_to_axis_full_width_ratio_max=float(widths.max()),
        time_5_pca_lower=pca_lower[-1].tolist(),time_5_pca_upper=pca_upper[-1].tolist(),
        figures=figures,envelopes_sha256=digest(out/'training_envelopes.npz'),
        reachability_report_sha256=digest(out/'report.json'),geometry_manifest_sha256=digest(pca/'manifest.json'),
        dataset_manifest_sha256=digest(data/'manifest.json'),script_sha256=digest(Path(__file__)),
        supporting_source_sha256=dict(geometry=digest(root/'python/residual_geometry.py'),loader=digest(root/'python/family_training.py')))
    (out/'training_envelope_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
