"""Author-checkpoint DDReach baseline with explicit fine-grid assumptions."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[key] = '1'

import numpy as np
from scipy.io import loadmat, savemat
from calibration import calibrate_scores


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def interpolate_coarse(coarse, initial):
    coarse, initial = np.asarray(coarse), np.asarray(initial)
    if coarse.ndim != 3 or initial.shape != (len(coarse), coarse.shape[2]):
        raise ValueError('Expected sample-by-time-by-state coarse predictions and matching initial states')
    fine = np.empty((len(coarse), 2*coarse.shape[1], coarse.shape[2]))
    fine[:, 1::2] = coarse
    fine[:, 0::2] = .5*(np.concatenate([initial[:, None], coarse[:, :-1]], axis=1)+coarse)
    return fine


def fit_lp_scales(errors, initial_scales):
    errors, scales = np.abs(np.asarray(errors)), np.asarray(initial_scales)
    if errors.ndim != 2 or scales.shape != errors.shape[1:] or np.any(scales <= 0) or not np.isfinite(errors).all():
        raise ValueError('LP scaling requires finite residuals and positive initial scales')
    scores = (errors/scales).max(1)
    return np.divide(errors, scores[:, None], out=np.zeros_like(errors), where=scores[:, None] > 0).max(0)


def axis_scores(errors, scales):
    magnitude = np.abs(errors)
    normalized = np.divide(magnitude, scales, out=np.zeros_like(magnitude), where=scales > 0)
    normalized[(scales == 0) & (magnitude > 0)] = np.inf
    return normalized.reshape(len(errors), -1).max(1)


def load_author_model(folder):
    folder = Path(folder)
    manifest = json.loads((folder/'manifest.json').read_text())
    # Pin downloaded checkpoint bytes through the research audit manifest.
    net = loadmat(folder/'Main_network_Quad_stochasticsystem.mat', simplify_cells=True)['net']
    weights = [np.asarray(w) for w in net['weights']]
    biases = [np.asarray(b).ravel() for b in net['biases']]
    alpha = loadmat(folder/'Alpha_params_Quad_stochasticsystem.mat', simplify_cells=True)['alpha_values']
    if [w.shape for w in weights] != [(200, 12), (400, 200), (600, 400)] or np.any(alpha <= 0):
        raise ValueError('Unexpected author checkpoint')
    return weights, biases, np.asarray(alpha).reshape(50, 12)


def predict_fine(x, weights, biases):
    hidden = x
    for w, b in zip(weights[:-1], biases[:-1]):
        hidden = np.maximum(hidden @ w.T + b, 0)
    coarse = (hidden @ weights[-1].T + biases[-1]).reshape(len(x), 50, 12)
    return interpolate_coarse(coarse, x)


def read_chunk(dataset, record):
    filename = (Path(dataset)/record['file']).resolve()
    if not filename.is_relative_to(Path(dataset).resolve()) or digest(filename) != record['file_sha256']:
        raise ValueError('Dataset path/checksum mismatch')
    data = loadmat(filename, variable_names=['samples'], simplify_cells=True)['samples']
    n = record['num_trajectories']
    x = np.asarray(data['initial_states']).reshape(12, n).T
    states = np.asarray(data['states']).reshape(12, 101, n).transpose(2, 1, 0)
    if not np.isfinite(states).all() or not np.array_equal(x, states[:, 0]):
        raise ValueError('Invalid trajectory chunk')
    return x, states[:, 1:]


def calibrate_author_baseline(root, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    author = root/'output/reference/baseline_audit'
    dataset = root/'data/generated/hover_exp1_v1'
    manifest = json.loads((dataset/'manifest.json').read_text())
    weights, biases, alpha = load_author_model(author)
    initial_scales = interpolate_coarse((1/alpha)[None], np.zeros((1, 12)))[0]
    lp_records = []
    lp_x, lp_y = [], []
    for record in manifest['chunks']:
        if record['split'] != 'train' or sum(len(x) for x in lp_x) >= 2000:
            continue
        x, y = read_chunk(dataset, record)
        remaining = 2000-sum(len(a) for a in lp_x)
        lp_x.append(x[:remaining]); lp_y.append(y[:remaining]); lp_records.append(record)
    x, y = np.concatenate(lp_x), np.concatenate(lp_y)
    if len(x) != 2000:
        raise ValueError('Need exactly 2,000 LP-fitting trajectories')
    started = time.perf_counter()
    errors = y-predict_fine(x, weights, biases)
    scales = fit_lp_scales(errors.reshape(2000, -1), initial_scales.ravel()).reshape(100, 12)
    if np.any(scales <= 0):
        raise ValueError('Unexpected zero fitted baseline scale')
    config = dict(method='2024 DDReach author-checkpoint reconstruction', author_training_rerun=False,
        model_sha256=digest(author/'Main_network_Quad_stochasticsystem.mat'),
        alpha_sha256=digest(author/'Alpha_params_Quad_stochasticsystem.mat'),
        dataset_manifest_sha256=digest(dataset/'manifest.json'), lp_count=2000,
        lp_files=[r['file'] for r in lp_records], lp_rule='analytic Equation (4.3)',
        interpolation='linear between 0.1-second outputs; first .05 prediction=(x0+first output)/2',
        scale_interpolation='linear interpolation of positive omega=1/alpha; zero initial error scale',
        boundary_rule_is_assumption=True, coverage='0.9999', shift='0',
        source_sha256=digest(Path(__file__)))
    out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    shutil.copy2(Path(__file__), out/'source.py')
    np.save(out/'frozen_scales.npy', scales)  # frozen before calibration access
    scores, files = [], []
    for record in manifest['chunks']:
        if record['split'] != 'calibration':
            continue
        cx, cy = read_chunk(dataset, record)
        scores.append(axis_scores(cy-predict_fine(cx, weights, biases), scales))
        files.append(record['file'])
    scores = np.concatenate(scores)
    if len(scores) != 20000:
        raise ValueError('Need the complete reserved calibration set')
    result = calibrate_scores(scores, '.9999', '0')
    np.savez_compressed(out/'calibration.npz', scores=scores, scales=scales, radius=result.threshold,
                        initial_scales=initial_scales)
    savemat(out/'calibration.mat', dict(scales=scales.T, radius=result.threshold,
        check_inputs=x[:32].T, check_predictions=predict_fine(x[:32], weights, biases).reshape(32, 1200).T))
    report = dict(status='complete', method=config['method'], lp_count=2000, calibration_count=len(scores),
        calibration=asdict(result), runtime_seconds=time.perf_counter()-started,
        author_training_rerun=False, config_sha256=digest(out/'config.json'),
        calibration_files=files, lp_files=config['lp_files'],
        files={name: digest(out/name) for name in ['frozen_scales.npy', 'calibration.npz', 'calibration.mat']})
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    result = calibrate_author_baseline(root, root/'output/baseline/ddreach_author_checkpoint')
    print(json.dumps(result, indent=2))
