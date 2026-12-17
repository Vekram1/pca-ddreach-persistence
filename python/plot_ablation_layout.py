"""Explain the four-way ablation using a saved, calibrated 2D synthetic case."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / 'output/research_completion_v1/synthetic'
    report = json.loads((source / 'report.json').read_text())
    fits_file = source / 'fits.npz'
    assert hashlib.sha256(fits_file.read_bytes()).hexdigest() == report['fits_sha256']
    row = next(r for r in report['results']
               if r['dimension'] == 2 and r['covariance_condition_number'] == 100
               and r['distribution'] == 'gaussian' and r['repeat'] == 0
               and r['orientation'] == 'fixed_random_orthogonal')
    case = row['case']
    with np.load(fits_file) as saved:
        g = {key[len(case) + 1:]: saved[key].copy()
             for key in saved.files if key.startswith(case + '_')}

    grid = [['axis_box', 'axis_ellipsoid'], ['pca_box', 'pca_ellipsoid']]
    short = dict(axis_box='SAB', axis_ellipsoid='SAE',
                 pca_box='PCB: reconstructed baseline', pca_ellipsoid='PME: primary extension')
    colors = ['#27659b', '#b95a26']
    boundaries = {}
    for name in sum(grid, []):
        basis = np.eye(2) if name.startswith('axis') else g['basis']
        scales = g['axis_scales'] if name.startswith('axis') else g['scales']
        radius = row['methods'][name]['radius']
        if name.endswith('box'):
            unit = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
            half = np.abs(basis) @ (radius * scales)
        else:
            theta = np.linspace(0, 2 * np.pi, 720)
            unit = np.column_stack([np.cos(theta), np.sin(theta)])
            half = radius * np.sqrt((basis * scales) ** 2 @ np.ones(2))
        boundary = (unit * (radius * scales)) @ basis.T + g['mean']
        np.testing.assert_allclose(2 * half, row['methods'][name]['widths'], atol=1e-12, rtol=0)
        normalized = (boundary - g['mean']) @ basis / scales
        norm = np.abs(normalized).max(1) if name.endswith('box') else np.linalg.norm(normalized, axis=1)
        np.testing.assert_allclose(norm, radius, atol=1e-12, rtol=0)
        boundaries[name] = boundary, basis, scales, radius

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.titlesize': 13, 'axes.labelsize': 12,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.17, right=.975, bottom=.17, top=.85, hspace=.28, wspace=.12)
    all_boundaries = np.concatenate([v[0] for v in boundaries.values()])
    extent = np.max(np.abs(all_boundaries), axis=0) * 1.13
    for r, names in enumerate(grid):
        for c, name in enumerate(names):
            ax = axes[r, c]
            boundary, basis, scales, radius = boundaries[name]
            ax.fill(boundary[:, 0], boundary[:, 1], color=colors[c], alpha=.065, zorder=1)
            ax.scatter(g['illustration_points'][:, 0], g['illustration_points'][:, 1],
                       s=5, color='#737373', alpha=.32, linewidths=0, zorder=2, rasterized=True)
            for j in range(2):
                tips = g['mean'] + np.array([[-1], [1]]) * basis[:, j] * radius * scales[j]
                ax.plot(tips[:, 0], tips[:, 1], color='#6b6b6b', lw=1, ls=(0, (4, 3)), zorder=3)
            ax.plot(boundary[:, 0], boundary[:, 1], color=colors[c], lw=2.1, zorder=4)
            ax.plot(*g['mean'], '+', color='#303030', ms=7, mew=1.2, zorder=5)
            ax.set_title(short[name], pad=8)
            ax.set(xlim=(-extent[0], extent[0]), ylim=(-extent[1], extent[1]), aspect='equal')
            ax.set_xticks([-5, 0, 5]); ax.set_yticks([-2, 0, 2])
            ax.tick_params(labelsize=10, length=3, colors='#454545')
            for spine in ax.spines.values():
                spine.set_color('#c0c0c0'); spine.set_linewidth(.7)
            if r == 1: ax.set_xlabel('Error component 1')
            if c == 0: ax.set_ylabel('Error component 2')
    fig.text(.5, .965, 'Two choices, four error regions', ha='center', va='top', fontsize=19)
    fig.text(.365, .905, 'BOX', ha='center', fontsize=14)
    fig.text(.785, .905, 'ELLIPSOID', ha='center', fontsize=14)
    fig.text(.06, .70, 'ORIGINAL\nDIRECTIONS', ha='center', va='center', fontsize=12, linespacing=1.5)
    fig.text(.06, .32, 'PCA\nDIRECTIONS', ha='center', va='center', fontsize=12, linespacing=1.5)
    handles = [Line2D([], [], marker='o', linestyle='none', color='#737373', markersize=5,
                      label='Same test errors in every panel'),
               Line2D([], [], color='#6b6b6b', lw=1, ls='--', label='Fitted axis directions')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.56, .075), ncol=2,
               frameon=False, fontsize=11)
    fig.text(.56, .035, 'Saved 2D artificial-error case; every boundary separately calibrated at 99.99%.',
             ha='center', fontsize=10)
    out = root / 'paper_figures'
    for ext in ['png', 'pdf', 'svg']:
        target = out / f'geometry_ablation_2x2.{ext}'
        fig.savefig(target, dpi=180, facecolor='white')
        print(target)
    plt.close(fig)


if __name__ == '__main__':
    main()
