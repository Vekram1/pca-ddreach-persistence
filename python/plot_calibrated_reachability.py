"""Plot calibrated hover flowpipe projections over the cached training bands."""
import argparse
import json
from pathlib import Path

from plot_training_reachability import digest, inflate_coordinate_bounds
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from calibration import calibrate_scores
from residual_geometry import ResidualGeometry


def plot_calibrated_reachability(root, calibration):
    root, calibration = Path(root).resolve(), Path(calibration).resolve()
    reach = root/'output/reachability/hover_family_v2_training'
    pca = root/'output/pca/hover_family_v2'
    family = root/'output/training/hover_family_v2'
    dataset = root/'data/generated/hover_exp1_v1'
    cr = json.loads((calibration/'report.json').read_text())
    config = json.loads((calibration/'config.json').read_text())
    rr = json.loads((reach/'report.json').read_text())
    tr = json.loads((reach/'training_envelope_report.json').read_text())
    gm = json.loads((pca/'manifest.json').read_text())
    for key, path in [('dataset_manifest_sha256', dataset/'manifest.json'),
                      ('family_manifest_sha256', family/'manifest.json'),
                      ('geometry_manifest_sha256', pca/'manifest.json')]:
        if cr[key] != digest(path) or (key != 'dataset_manifest_sha256' and rr[key] != cr[key]):
            raise ValueError('Frozen calibration/reachability provenance mismatch')
    if (cr['status'] != 'complete' or rr['status'] != 'complete' or rr['model_count'] != 100
            or rr['bounds_sha256'] != digest(reach/'bounds.mat')
            or gm['files']['geometry.npz'] != digest(pca/'geometry.npz')
            or gm['dataset_manifest_sha256'] != cr['dataset_manifest_sha256']
            or tr['reachability_report_sha256'] != digest(reach/'report.json')
            or tr['envelopes_sha256'] != digest(reach/'training_envelopes.npz')
            or tr['training_count'] != 42000):
        raise ValueError('Corrupted reachability or training-band cache')
    for name, checksum in cr['files'].items():
        if digest(calibration/name) != checksum:
            raise ValueError('Corrupted calibration artifact')
    if config['geometry_npz_sha256'] != digest(pca/'geometry.npz'):
        raise ValueError('Changed calibrated geometry')
    scores = np.load(calibration/'scores.npz')
    for key, name in [('pca', 'pca_scores'), ('axis', 'axis_scores')]:
        result = calibrate_scores(scores[name], config['coverage'], config['shift'])
        if result.threshold != cr[key]['threshold'] or result.rank != cr[key]['rank']:
            raise ValueError('Calibration threshold does not match saved scores')
    raw = loadmat(reach/'bounds.mat')
    lower, upper, times = raw['lower'].T, raw['upper'].T, raw['time'].ravel()
    g, training = np.load(pca/'geometry.npz'), np.load(reach/'training_envelopes.npz')
    if lower.shape != (101, 12) or not np.array_equal(times, training['time']):
        raise ValueError('Unexpected time/coordinate indexing')
    pca_lower, pca_upper = lower.copy(), upper.copy()
    axis_lower, axis_upper = lower.copy(), upper.copy()
    pca_radius, axis_radius = cr['pca']['threshold'], cr['axis']['threshold']
    for q in range(100):
        geometry = ResidualGeometry(g['mean'][q], g['basis'][q], g['eigenvalues'][q], g['omega'][q])
        pca_lower[q+1], pca_upper[q+1] = inflate_coordinate_bounds(lower[q+1], upper[q+1], geometry, pca_radius)
        axis_lower[q+1] -= axis_radius*g['origin_axis_scale'][q]
        axis_upper[q+1] += axis_radius*g['origin_axis_scale'][q]
    empirical_lower, empirical_upper, quantiles = [training[k] for k in ['empirical_lower', 'empirical_upper', 'empirical_quantiles']]
    violations = {}
    for name, lo, hi in [('pca', pca_lower, pca_upper), ('axis', axis_lower, axis_upper)]:
        for split, low, high in [('training', empirical_lower, empirical_upper),
                                 ('calibration', scores['empirical_lower'], scores['empirical_upper'])]:
            violation = max(0., float(np.max(lo-low)), float(np.max(high-hi)))
            violations[f'{name}_{split}_max_coordinate_violation'] = violation
            if violation > 1e-9:
                raise ValueError(f'{name} envelope does not enclose the observed {split} projections')
    np.savez_compressed(calibration/'calibrated_envelopes.npz', time=times,
        surrogate_lower=lower, surrogate_upper=upper, pca_lower=pca_lower, pca_upper=pca_upper,
        axis_lower=axis_lower, axis_upper=axis_upper, empirical_lower=empirical_lower,
        empirical_upper=empirical_upper, empirical_quantiles=quantiles,
        pca_radius=pca_radius, axis_radius=axis_radius)
    figures = []
    paper_limits = np.array([[-3, 3], [-3, 3], [-.5, 2], [-1.5, 1.5], [-2, 2], [-3, 1]]+[[-.15, .15]]*6)
    for zoom in [False, True]:
        fig, axes = plt.subplots(3, 4, figsize=(15.5, 9), sharex=True)
        for s, ax in enumerate(axes.flat):
            ax.fill_between(times, empirical_lower[:, s], empirical_upper[:, s], color='#e2efe0', label='Training range')
            ax.fill_between(times, quantiles[0, :, s], quantiles[4, :, s], color='#b8dcb8', label='90% training band')
            ax.fill_between(times, quantiles[1, :, s], quantiles[3, :, s], color='#91c391', label='50% training band')
            ax.plot(times, quantiles[2, :, s], color='#669966', linewidth=.8)
            ax.plot(times, axis_lower[:, s], color='#e02020', linewidth=1.05, label='Calibrated axis-error ablation')
            ax.plot(times, axis_upper[:, s], color='#e02020', linewidth=1.05)
            ax.plot(times, pca_lower[:, s], color='#204be0', linewidth=1.15, label='Calibrated PCA bounds')
            ax.plot(times, pca_upper[:, s], color='#204be0', linewidth=1.15)
            low = min(pca_lower[:, s].min(), axis_lower[:, s].min(), empirical_lower[:, s].min())
            high = max(pca_upper[:, s].max(), axis_upper[:, s].max(), empirical_upper[:, s].max())
            margin = max((high-low)*.045, 1e-5)
            lo, hi = low-margin, high+margin
            if not zoom:
                lo, hi = min(lo, paper_limits[s, 0]), max(hi, paper_limits[s, 1])
            ax.set(xlim=(0, 5), ylim=(lo, hi), title=f'$x_{{{s+1}}}$', xlabel='Time (seconds)')
            ax.set_xticks(np.arange(6))
            ax.tick_params(labelbottom=True, labelsize=8)
            ax.grid(alpha=.15)
            if zoom and hi-lo < .05:
                ax.ticklabel_format(style='sci', scilimits=(-2, 2), axis='y')
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=5, fontsize=8.5, bbox_to_anchor=(.5, .003))
        shift_label = 'no distribution shift' if cr['pca']['shift'] == 0 else f"shift bound {cr['pca']['shift']:g}"
        fig.suptitle('Calibrated reachability bounds over 42,000 training trajectories\n'
            f"Target coverage {100*cr['pca']['coverage']:.4g}%, {shift_label}; {cr['calibration_count']:,} calibration trajectories. "
            f'PCA radius {pca_radius:.4f}; axis radius {axis_radius:.4f}.', fontsize=12)
        fig.tight_layout(rect=(0, .035, 1, .94))
        path = root/'output/figures'/('hover_training_42000_calibrated_bounds'+('_zoom' if zoom else '')+'.png')
        fig.savefig(path, dpi=160)
        plt.close(fig)
        figures.append(dict(file=str(path.relative_to(root)), sha256=digest(path)))
    pca_width = pca_upper[1:] - pca_lower[1:]
    old_width = training['pca_upper'][1:] - training['pca_lower'][1:]
    axis_width = axis_upper[1:] - axis_lower[1:]
    report = dict(status='calibrated_projection_envelopes', training_count=42000, calibration_count=cr['calibration_count'],
        nominal_coverage=cr['pca']['coverage'], shift=cr['pca']['shift'], pca_radius=pca_radius, axis_radius=axis_radius,
        surrogate_method=rr['method'], input_partition_count=rr['input_partition_count'],
        geometry_refitted=False, models_refitted=False, calibration_report_sha256=digest(calibration/'report.json'),
        reachability_report_sha256=digest(reach/'report.json'), training_band_report_sha256=digest(reach/'training_envelope_report.json'),
        geometry_manifest_sha256=digest(pca/'manifest.json'), script_sha256=digest(Path(__file__)),
        support_source_sha256=digest(root/'python/plot_training_reachability.py'),
        calibrated_envelopes_sha256=digest(calibration/'calibrated_envelopes.npz'),
        pca_full_width_change_vs_training_radius_one_min=float((pca_width/old_width).min()),
        pca_full_width_change_vs_training_radius_one_median=float(np.median(pca_width/old_width)),
        pca_full_width_change_vs_training_radius_one_max=float((pca_width/old_width).max()),
        pca_to_axis_full_width_ratio_median=float(np.median(pca_width/axis_width)),
        time_5_pca_lower=pca_lower[-1].tolist(), time_5_pca_upper=pca_upper[-1].tolist(),
        axis_comparison=cr['axis_comparison'], independent_test_count=0,
        guarantee_scope=cr['guarantee_scope'], figures=figures, **violations)
    (calibration/'plot_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, default=root/'output/calibration/hover_family_v2_delta_0.9999_tau_0')
    args = parser.parse_args()
    plot_calibrated_reachability(root, args.calibration)
