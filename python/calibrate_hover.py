"""Calibrate frozen hover PCA and axis-error scores on reserved trajectories."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[name] = '1'

import numpy as np
from scipy.io import loadmat, savemat
from calibration import calibrate_scores, paper_calibration_rank
from residual_geometry import ResidualGeometry, residual_scores


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def calibrate_hover(dataset, family, pca, out, coverage='0.9999', shift='0'):
    dataset, family, pca, out = [Path(p).resolve() for p in [dataset, family, pca, out]]
    if out.exists():
        raise FileExistsError(out)
    data = json.loads((dataset/'manifest.json').read_text())
    fm = json.loads((family/'manifest.json').read_text())
    fc = json.loads((family/'config.json').read_text())
    gm = json.loads((pca/'manifest.json').read_text())
    data_hash, family_hash, geometry_hash = [digest(folder/'manifest.json') for folder in [dataset, family, pca]]
    if (data['status'] != 'complete' or fm['status'] != 'complete' or gm['status'] != 'complete'
            or fc['dataset_manifest_sha256'] != data_hash or gm['dataset_manifest_sha256'] != data_hash
            or gm['family_manifest_sha256'] != family_hash
            or fm['training_samples'] != data['training_count']
            or [r['step'] for r in fm['segments']] != list(range(1, 101))
            or gm['files']['geometry.npz'] != digest(pca/'geometry.npz')):
        raise ValueError('Frozen dataset, model, or geometry provenance mismatch')
    count = data['calibration_count']
    paper_calibration_rank(count, coverage, shift)  # reject infeasibility before any chunk is opened
    records = [r for r in data['chunks'] if r['split'] == 'calibration']
    train_paths = {(dataset/r['file']).resolve() for r in data['chunks'] if r['split'] == 'train'}
    train_hashes = {r['file_sha256'] for r in data['chunks'] if r['split'] == 'train'}
    paths = [(dataset/r['file']).resolve() for r in records]
    if (not records or sum(r['num_trajectories'] for r in records) != count
            or len(set(paths)) != len(paths) or len({r['file_sha256'] for r in records}) != len(records)
            or any(not path.is_relative_to(dataset) or path in train_paths for path in paths)
            or any(r['file_sha256'] in train_hashes for r in records)):
        raise ValueError('Invalid, duplicated, or overlapping calibration chunks')
    models = []
    for record in fm['segments']:
        path = (family/record['refit_file']).resolve()
        if not path.is_relative_to(family) or digest(path) != record['refit_sha256']:
            raise ValueError('Frozen surrogate checksum/path mismatch')
        net = loadmat(path)
        if (net['W1'].shape != (24, 12) or net['W2'].shape != (12, 24)
                or any(not np.isfinite(net[k]).all() for k in ['W1', 'b1', 'W2', 'b2'])):
            raise ValueError('Invalid frozen surrogate weights')
        models.append(net)
    with np.load(pca/'geometry.npz') as archive:
        g = {k: archive[k].copy() for k in archive.files}
    for name, shape in [('mean', (100, 12)), ('basis', (100, 12, 12)), ('omega', (100, 12)),
                        ('eigenvalues', (100, 12)), ('origin_axis_scale', (100, 12))]:
        if g[name].shape != shape or not np.isfinite(g[name]).all():
            raise ValueError('Invalid frozen geometry')
    if (np.any(g['omega'] < 0) or np.any(g['origin_axis_scale'] < 0)
            or not np.allclose(g['basis'].transpose(0, 2, 1) @ g['basis'], np.eye(12), atol=1e-12, rtol=0)):
        raise ValueError('Invalid frozen geometry scales or basis')
    geometries = [ResidualGeometry(g['mean'][q], g['basis'][q], g['eigenvalues'][q], g['omega'][q]) for q in range(100)]
    axes = [ResidualGeometry(np.zeros(12), np.eye(12), np.zeros(12), g['origin_axis_scale'][q]) for q in range(100)]
    sources = [Path(__file__), Path(__file__).with_name('calibration.py'), Path(__file__).with_name('residual_geometry.py')]
    config = dict(coverage=str(coverage), shift=str(shift), rule='PCA-DDReach Equation (4)',
        dataset_manifest_sha256=data_hash, family_manifest_sha256=family_hash, geometry_manifest_sha256=geometry_hash,
        geometry_npz_sha256=digest(pca/'geometry.npz'), model_files=fm['segments'],
        source_sha256={p.name: digest(p) for p in sources}, geometry_refitted=False, models_refitted=False,
        score_scope='one maximum over all 100 future times and all 12 coordinates per trajectory',
        axis_comparison='separately calibrated origin-centered axis-error ablation on the same surrogates; not full 2024 DDReach')
    out.mkdir(parents=True)
    (out/'source').mkdir()
    for path in sources:
        shutil.copy2(path, out/'source'/path.name)
    write_json(out/'config.json', config)  # freeze the calculation before reading reserved trajectories
    scores = np.empty(count)
    axis_scores = np.empty(count)
    initial = np.empty((count, 12))
    winners = np.zeros(count, dtype=np.int64)
    minimum, maximum = np.full((101, 12), np.inf), np.full((101, 12), -np.inf)
    provenance = []
    cursor = 0
    started = time.perf_counter()
    for record, path in zip(records, paths):
        if digest(path) != record['file_sha256']:
            raise ValueError('Calibration chunk checksum mismatch')
        samples = loadmat(path, variable_names=['samples'], simplify_cells=True)['samples']
        n = record['num_trajectories']
        x = np.asarray(samples['initial_states']).reshape(12, n).T
        states = np.asarray(samples['states']).reshape(12, 101, n).transpose(2, 1, 0)
        if (not np.isfinite(states).all() or not np.isfinite(x).all()
                or not np.array_equal(states[:, 0], x)
                or np.any(np.abs(x[:, :6]) > .2+1e-12) or np.any(x[:, 6:] != 0)):
            raise ValueError('Invalid calibration states or initial support')
        local, axis_local = np.zeros(n), np.zeros(n)
        for q, net in enumerate(models):
            predicted = np.maximum(x @ net['W1'].T + net['b1'].ravel(), 0) @ net['W2'].T + net['b2'].ravel()
            errors = states[:, q+1] - predicted
            current = residual_scores(errors, geometries[q])
            winners[cursor:cursor+n][current > local] = q+1
            local = np.maximum(local, current)
            axis_local = np.maximum(axis_local, residual_scores(errors, axes[q]))
        scores[cursor:cursor+n], axis_scores[cursor:cursor+n] = local, axis_local
        initial[cursor:cursor+n] = x
        minimum, maximum = np.minimum(minimum, states.min(0)), np.maximum(maximum, states.max(0))
        provenance.append(dict(file=record['file'], sha256=record['file_sha256'],
                               start_index=cursor, stop_index=cursor+n, seed=record.get('seed')))
        cursor += n
        print(f'Scored {cursor}/{count} calibration trajectories.', flush=True)
    if cursor != count or len(np.unique(initial, axis=0)) != count:
        raise ValueError('Calibration count mismatch or duplicate initial states')
    pca_result, axis_result = calibrate_scores(scores, coverage, shift), calibrate_scores(axis_scores, coverage, shift)
    np.savez_compressed(out/'scores.npz', pca_scores=scores, axis_scores=axis_scores, initial_states=initial,
        pca_worst_time_step=winners, empirical_lower=minimum, empirical_upper=maximum)
    savemat(out/'scores.mat', dict(pca_scores=scores[:, None], axis_scores=axis_scores[:, None],
                                  pca_threshold=pca_result.threshold, axis_threshold=axis_result.threshold))
    report = dict(status='complete', calibration_count=count, calibration_chunks=len(records), calibration_accessed=True,
        training_accessed=False, geometry_refitted=False, models_refitted=False,
        pca=asdict(pca_result), axis=asdict(axis_result), calibration_files=provenance,
        pca_score_quantiles={str(p): float(np.quantile(scores, p)) for p in [0, .5, .9, .99, .9999, 1]},
        axis_score_quantiles={str(p): float(np.quantile(axis_scores, p)) for p in [0, .5, .9, .99, .9999, 1]},
        pca_calibration_scores_above_threshold=int(np.count_nonzero(scores > pca_result.threshold)),
        axis_calibration_scores_above_threshold=int(np.count_nonzero(axis_scores > axis_result.threshold)),
        largest_pca_score_index=int(np.argmax(scores)),
        largest_pca_score_time_step=int(winners[np.argmax(scores)]), runtime_seconds=time.perf_counter()-started,
        guarantee_scope='marginal whole-trajectory inclusion at the 100 recorded future times under the specified shift assumption; not an independent test result',
        axis_comparison=config['axis_comparison'], dataset_manifest_sha256=data_hash,
        family_manifest_sha256=family_hash, geometry_manifest_sha256=geometry_hash,
        files={name: digest(out/name) for name in ['scores.npz', 'scores.mat', 'config.json']})
    # Ensure the frozen metadata still matches after scoring; never tune geometry here.
    if [digest(folder/'manifest.json') for folder in [dataset, family, pca]] != [data_hash, family_hash, geometry_hash]:
        raise ValueError('Frozen input changed during calibration')
    write_json(out/'report.json', report)
    return report


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=root/'data/generated/hover_exp1_v1')
    parser.add_argument('--family', type=Path, default=root/'output/training/hover_family_v2')
    parser.add_argument('--pca', type=Path, default=root/'output/pca/hover_family_v2')
    parser.add_argument('--output', type=Path, default=root/'output/calibration/hover_family_v2_delta_0.9999_tau_0')
    parser.add_argument('--coverage', default='0.9999')
    parser.add_argument('--shift', default='0')
    args = parser.parse_args()
    result = calibrate_hover(args.dataset, args.family, args.pca, args.output, args.coverage, args.shift)
    print(json.dumps({k: result[k] for k in ['status', 'calibration_count', 'pca', 'axis', 'runtime_seconds']}, indent=2))
