"""Summarize fitted training geometry without reading calibration data."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.spatial import ConvexHull


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry',type=Path,default=root/'output/pca/hover_family_v2')
    args = parser.parse_args()
    folder = args.geometry
    report = json.loads((folder/'report.json').read_text())
    config = json.loads((folder/'config.json').read_text())
    arrays = np.load(folder/'geometry.npz')
    samples = np.load(folder/'plot_samples.npz')['errors']
    rows = report['segments']; names = config['state_names']
    times = arrays['times']
    explained = np.array([r['explained_variance_ratio'] for r in rows])
    ratios = np.array([r['pca_to_centered_axis_volume_ratio'] for r in rows])
    widths = np.array([r['pca_to_centered_axis_coordinate_width_ratio'] for r in rows])
    correlation = np.array([r['max_absolute_state_correlation'] for r in rows])
    biases = np.abs(np.array([r['mean_over_std'] for r in rows]))
    best_pair = int(np.argmax(correlation))
    bias_step,bias_state = np.unravel_index(np.argmax(biases),biases.shape)
    summary = dict(status='training_geometry_fitted_and_diagnosed',training_count=report['training_count'],
        segment_count=100,directions_retained=12,calibration_accessed=False,
        pca_volume_smaller_than_centered_axis_at_steps=int((ratios<1).sum()),
        pca_to_centered_axis_volume_ratio_min=float(ratios.min()),
        pca_to_centered_axis_volume_ratio_median=float(np.median(ratios)),
        pca_to_centered_axis_volume_ratio_max=float(ratios.max()),
        volume_ratio_worst_step=int(np.argmax(ratios)+1),
        first_two_variance_fraction_min=float(explained[:,:2].sum(1).min()),
        first_two_variance_fraction_median=float(np.median(explained[:,:2].sum(1))),
        first_two_variance_fraction_max=float(explained[:,:2].sum(1).max()),
        maximum_absolute_state_correlation=float(correlation[best_pair]),
        maximum_correlation_step=best_pair+1,maximum_correlation_states=rows[best_pair]['strongest_pair_names'],
        maximum_mean_in_state_standard_deviations=float(biases.max()),
        maximum_bias_step=int(bias_step+1),maximum_bias_state=names[bias_state],
        numerical_rank_range=[min(r['numerical_rank'] for r in rows),max(r['numerical_rank'] for r in rows)],
        zero_scale_count=sum(r['zero_scale_count'] for r in rows),
        maximum_principal_correlation=max(r['max_absolute_principal_correlation'] for r in rows),
        max_covariance_condition_number=float(np.max(arrays['eigenvalues'][:,0]/arrays['eigenvalues'][:,-1])),
        max_reconstruction_error=max(r['max_reconstruction_error'] for r in rows),
        x_projected_width_ratio_range=[float(widths[:,0].min()),float(widths[:,0].max())],
        y_projected_width_ratio_range=[float(widths[:,1].min()),float(widths[:,1].max())],
        volume_comparison='uncalibrated radius-one training enclosures using the same models and errors',
        representative_steps=[rows[i] for i in [0,49,99]],
        geometry_manifest_sha256=hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

    green,red,blue = '#669966','#c93636','#3974a3'
    fig,axes = plt.subplots(2,2,figsize=(11,7))
    ax = axes[0,0]
    ax.plot(times,explained[:,:2].sum(1)*100,color=green,label='First two PCs')
    ax.plot(times,explained[:,:6].sum(1)*100,color='#777777',linestyle='--',label='First six PCs')
    ax.set(ylabel='Variance explained (%)',ylim=(35,102)); ax.legend(fontsize=8)
    ax = axes[0,1]
    ax.semilogy(times,ratios,color=red)
    ax.axhline(1,color='#777777',linestyle='--')
    ax.set(ylabel='12D volume ratio: PCA / centered axis box')
    ax = axes[1,0]
    ax.plot(times,correlation,color=green)
    ax.set(ylabel='Strongest absolute state-error correlation',ylim=(0,1))
    ax = axes[1,1]
    ax.plot(times,widths[:,0],color=red,label='x projection')
    ax.plot(times,widths[:,1],color=blue,label='y projection')
    ax.axhline(1,color='#777777',linestyle='--')
    ax.set(ylabel='Projected width ratio: PCA / axis box'); ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.set_xlabel('Prediction time (seconds)'); ax.grid(alpha=.15)
    fig.suptitle('Training residual PCA: full 12D geometry, before calibration')
    fig.tight_layout(); fig.savefig(folder/'geometry_summary.png',dpi=180); plt.close(fig)

    signs = 2*((np.arange(2**12)[:,None]>>np.arange(12))&1)-1
    fig,axes = plt.subplots(2,3,figsize=(13,7))
    for column,q in enumerate([0,49,99]):
        mean,basis,omega = arrays['mean'][q],arrays['basis'][q],arrays['omega'][q]
        pair = rows[q]['strongest_pair']; errors = samples[:,q,:]
        ax = axes[0,column]
        ax.scatter(errors[:,pair[0]],errors[:,pair[1]],s=3,color=green,alpha=.18,rasterized=True)
        generators = basis[pair,:]*omega[None,:]
        corners = mean[pair]+signs@generators.T
        polygon = corners[ConvexHull(corners).vertices]
        ax.plot(*np.vstack([polygon,polygon[0]]).T,color=red,label='Full PCA-box projection')
        half = arrays['centered_axis_scale'][q,pair]
        ax.add_patch(Rectangle(mean[pair]-half,*(2*half),fill=False,edgecolor=blue,linestyle='--',label='Centered axis box'))
        ax.set(xlabel=f'{names[pair[0]]} error',ylabel=f'{names[pair[1]]} error',
            title=f'{times[q]:g} s: correlation {rows[q]["strongest_signed_correlation"]:.2f}')
        ax.ticklabel_format(style='sci',scilimits=(-2,2),axis='both')
        ax.legend(fontsize=7,loc='best')
        principal = (errors-mean)@basis
        ax = axes[1,column]
        ax.scatter(principal[:,0]/omega[0],principal[:,1]/omega[1],s=3,color=green,alpha=.18,rasterized=True)
        ax.add_patch(Rectangle((-1,-1),2,2,fill=False,edgecolor=red))
        ax.set(xlabel='PC 1 / training maximum',ylabel='PC 2 / training maximum',xlim=(-1.1,1.1),ylim=(-1.1,1.1))
        ax.set_aspect('equal',adjustable='box')
    fig.suptitle(f'Training-only enclosures at radius 1; all 12 directions retained\n{len(samples):,} residuals shown; geometry fitted to {report["training_count"]:,}')
    fig.tight_layout(); fig.savefig(folder/'residual_examples.png',dpi=180); plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k!='representative_steps'},indent=2))


if __name__=='__main__':
    main()
