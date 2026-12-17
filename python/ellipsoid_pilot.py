"""Development-only ellipsoid versus frozen PCA-box comparison."""
import argparse
from dataclasses import asdict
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
from ddreach_baseline import digest, read_chunk
from ellipsoid_geometry import ellipsoid_scores, ellipsoid_projection_bounds, ellipsoid_log_volume
from evaluate_hover_experiment import coverage_summary
from residual_geometry import ResidualGeometry, residual_scores, projection_bounds


def score_cohort(dataset, records, models, geometries, envelopes=None):
    if len(models) != 100 or len(geometries) != 100 or not records:
        raise ValueError('Expected 100 frozen models/geometries and a nonempty cohort')
    if any(r['split'] not in ['calibration', 'evaluation'] for r in records):
        raise ValueError('This pilot only scores calibration/evaluation development cohorts')
    envelopes = {} if envelopes is None else envelopes
    for low, high in envelopes.values():
        if low.shape != (101, 12) or high.shape != low.shape or np.any(low > high):
            raise ValueError('Unexpected envelope dimensions or ordering')
    box, ellipsoid, initials = [], [], []
    included = {name: [] for name in envelopes}
    timings = dict(io_seconds=0., prediction_seconds=0., box_score_seconds=0., ellipsoid_score_seconds=0.)
    start = time.perf_counter()
    count = 0
    for record in records:
        clock = time.perf_counter()
        x, y = read_chunk(dataset, record)
        timings['io_seconds'] += time.perf_counter()-clock
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite initial state')
        box_local, ellipsoid_local = np.zeros(len(x)), np.zeros(len(x))
        for q, (net, geometry) in enumerate(zip(models, geometries)):
            clock = time.perf_counter()
            predicted = np.maximum(x @ net['W1'].T + net['b1'].ravel(), 0) @ net['W2'].T + net['b2'].ravel()
            errors = y[:, q]-predicted
            timings['prediction_seconds'] += time.perf_counter()-clock
            clock = time.perf_counter()
            box_local = np.maximum(box_local, residual_scores(errors, geometry))
            timings['box_score_seconds'] += time.perf_counter()-clock
            clock = time.perf_counter()
            ellipsoid_local = np.maximum(ellipsoid_local, ellipsoid_scores(errors, geometry))
            timings['ellipsoid_score_seconds'] += time.perf_counter()-clock
        if not np.isfinite(ellipsoid_local).all():
            raise ValueError('No finite ellipsoid score exists for this frozen geometry')
        if np.any(ellipsoid_local < box_local-1e-12) or np.any(ellipsoid_local > np.sqrt(12)*box_local+1e-12):
            raise ValueError('L2/L-infinity score relation failed')
        box.append(box_local); ellipsoid.append(ellipsoid_local); initials.append(x)
        if envelopes:
            states = np.concatenate([x[:, None], y], axis=1)
            for name, (low, high) in envelopes.items():
                included[name].append(((states >= low-1e-9) & (states <= high+1e-9)).all(axis=(1, 2)))
        count += len(x)
        print(f"Scored {count} {record['split']} trajectories for the development pilot.", flush=True)
    return dict(box_scores=np.concatenate(box), ellipsoid_scores=np.concatenate(ellipsoid),
        initial_states=np.concatenate(initials), projection_included={k: np.concatenate(v) for k, v in included.items()},
        timings={**timings, 'wall_seconds': time.perf_counter()-start})


def run_pilot(root, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    family = root/'output/training/hover_family_v2'
    pca = root/'output/pca/hover_family_v2'
    calibration = root/'output/calibration/hover_family_v2_delta_0.9999_tau_0'
    evaluation = root/'output/evaluation/hover_experiment1_v1'
    exact = root/'output/reachability/hover_family_v2_exact_milp'
    fit_data, eval_data = root/'data/generated/hover_exp1_v1', root/'data/generated/hover_exp1_evaluation_v1'
    fm, gm, cr, vr, er = [json.loads((p/'manifest.json' if p in [family, pca] else p/'report.json').read_text())
                         for p in [family, pca, calibration, evaluation, exact]]
    data_manifest = json.loads((fit_data/'manifest.json').read_text())
    eval_manifest = json.loads((eval_data/'manifest.json').read_text())
    frozen = {str(p.relative_to(root)): digest(p) for p in [family/'manifest.json', pca/'manifest.json',
        calibration/'report.json', evaluation/'report.json', exact/'report.json', fit_data/'manifest.json', eval_data/'manifest.json']}
    if (fm['status'] != 'complete' or gm['status'] != 'complete' or cr['status'] != 'complete'
            or vr['status'] != 'complete' or er['status'] != 'complete'
            or gm['family_manifest_sha256'] != digest(family/'manifest.json')
            or cr['geometry_manifest_sha256'] != digest(pca/'manifest.json')
            or cr['dataset_manifest_sha256'] != digest(fit_data/'manifest.json')
            or vr['dataset_manifest_sha256'] != digest(eval_data/'manifest.json')
            or vr['calibration_report_sha256'] != digest(calibration/'report.json')
            or er['family_manifest_sha256'] != digest(family/'manifest.json')
            or er['geometry_manifest_sha256'] != digest(pca/'manifest.json')
            or er['bounds_sha256'] != digest(exact/'bounds.npz')
            or gm['files']['geometry.npz'] != digest(pca/'geometry.npz')
            or cr['files']['scores.npz'] != digest(calibration/'scores.npz')
            or vr['scores_sha256'] != digest(evaluation/'scores.npz')):
        raise ValueError('Frozen fit, cohort, calibration or reachability provenance mismatch')
    if [r['step'] for r in fm['segments']] != list(range(1, 101)):
        raise ValueError('A complete frozen model family is required')
    models = []
    for record in fm['segments']:
        path = (family/record['refit_file']).resolve()
        if not path.is_relative_to(family) or digest(path) != record['refit_sha256']:
            raise ValueError('Frozen surrogate checksum/path mismatch')
        models.append(loadmat(path))
    with np.load(pca/'geometry.npz') as archive:
        g = {k: archive[k].copy() for k in archive.files}
    geometries = [ResidualGeometry(g['mean'][q], g['basis'][q], g['eigenvalues'][q], g['omega'][q]) for q in range(100)]
    if g['basis'].shape != (100, 12, 12) or np.any(g['omega'] <= 0):
        raise ValueError('The pilot requires all 12 positive-scale PCA directions')
    with np.load(exact/'bounds.npz') as archive:
        raw_lower, raw_upper, times = [archive[k].copy() for k in ['lower', 'upper', 'time']]
    if raw_lower.shape != (101, 12) or not np.allclose(times, np.arange(101)*.05, atol=1e-14, rtol=0):
        raise ValueError('Unexpected frozen time indexing')
    sources = [Path(__file__), *[Path(__file__).with_name(name) for name in [
        'ellipsoid_geometry.py', 'residual_geometry.py', 'calibration.py', 'ddreach_baseline.py', 'evaluate_hover_experiment.py']]]
    config = dict(stage='development_only', date='2026-11-12', geometry_change='L-infinity box to L2 ellipsoid only',
        predictors_refitted=False, geometry_refitted=False, components_retained=12,
        development_calibration_count=20000, development_evaluation_count=30000,
        fresh_final_test_count=0, coverage='0.9999', shift='0',
        primary_metric='mean over 12 states of integrated width divided by frozen 2025 box integrated width',
        frozen_inputs=frozen, source_sha256={p.name: digest(p) for p in sources})
    out.mkdir(parents=True); (out/'source').mkdir()
    for path in sources:
        shutil.copy2(path, out/'source'/path.name)
    (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    cal_records = [r for r in data_manifest['chunks'] if r['split'] == 'calibration']
    if sum(r['num_trajectories'] for r in cal_records) != 20000:
        raise ValueError('Expected all 20,000 development calibration trajectories')
    cal = score_cohort(fit_data, cal_records, models, geometries)
    reference_cal = np.load(calibration/'scores.npz')
    np.testing.assert_allclose(cal['box_scores'], reference_cal['pca_scores'], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(cal['initial_states'], reference_cal['initial_states'])
    box_result = calibrate_scores(cal['box_scores'], '.9999', '0')
    ellipsoid_result = calibrate_scores(cal['ellipsoid_scores'], '.9999', '0')
    if box_result.threshold != cr['pca']['threshold']:
        raise ValueError('Box threshold did not reproduce the frozen baseline')
    box_low, box_high = raw_lower.copy(), raw_upper.copy()
    ellipsoid_low, ellipsoid_high = raw_lower.copy(), raw_upper.copy()
    box_log_volumes, ellipsoid_log_volumes = [], []
    support_started = time.perf_counter()
    for q, geometry in enumerate(geometries):
        lo, hi = projection_bounds(geometry, np.eye(12), box_result.threshold)
        box_low[q+1] += lo; box_high[q+1] += hi
        lo, hi = ellipsoid_projection_bounds(geometry, np.eye(12), ellipsoid_result.threshold)
        ellipsoid_low[q+1] += lo; ellipsoid_high[q+1] += hi
        box_log_volumes.append(float(np.log(2*box_result.threshold*geometry.omega).sum()))
        ellipsoid_log_volumes.append(ellipsoid_log_volume(geometry, ellipsoid_result.threshold))
    support_seconds = time.perf_counter()-support_started
    previous = np.load(root/'output/experiment1/envelopes.npz')
    np.testing.assert_allclose(box_low, previous['pca_lower'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(box_high, previous['pca_upper'], atol=1e-12, rtol=0)
    (out/'frozen_radii.json').write_text(json.dumps(dict(box=asdict(box_result), ellipsoid=asdict(ellipsoid_result)), indent=2)+'\n')
    dev = score_cohort(eval_data, eval_manifest['chunks'], models, geometries,
        envelopes=dict(box=(box_low, box_high), ellipsoid=(ellipsoid_low, ellipsoid_high)))
    reference_dev = np.load(evaluation/'scores.npz')
    np.testing.assert_allclose(dev['box_scores'], reference_dev['pca_scores'], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(dev['initial_states'], reference_dev['initial_states'])
    if len(dev['box_scores']) != 30000:
        raise ValueError('Expected all 30,000 exposed development evaluation trajectories')
    box_width = box_high-box_low
    ellipsoid_width = ellipsoid_high-ellipsoid_low
    integrated_ratios = np.trapezoid(ellipsoid_width, times, axis=0)/np.trapezoid(box_width, times, axis=0)
    coordinate_ratios = ellipsoid_width[1:]/box_width[1:]
    volume_ratios = np.exp(np.array(ellipsoid_log_volumes)-np.array(box_log_volumes))
    if np.max(np.abs(volume_ratios-volume_ratios[0])) > 1e-10:
        raise ValueError('Shared full-dimensional geometry must give a time-constant volume ratio')
    names = ['x', 'y', 'z', 'u', 'v', 'w', 'roll', 'pitch', 'yaw', 'p', 'q', 'r']
    np.savez_compressed(out/'scores.npz', calibration_box=cal['box_scores'], calibration_ellipsoid=cal['ellipsoid_scores'],
        development_box=dev['box_scores'], development_ellipsoid=dev['ellipsoid_scores'],
        box_projection_included=dev['projection_included']['box'], ellipsoid_projection_included=dev['projection_included']['ellipsoid'])
    savemat(out/'scores.mat', dict(calibration_box=cal['box_scores'][:, None], calibration_ellipsoid=cal['ellipsoid_scores'][:, None],
        development_box=dev['box_scores'][:, None], development_ellipsoid=dev['ellipsoid_scores'][:, None],
        box_radius=box_result.threshold, ellipsoid_radius=ellipsoid_result.threshold))
    np.savez_compressed(out/'envelopes.npz', time=times, box_lower=box_low, box_upper=box_high,
        ellipsoid_lower=ellipsoid_low, ellipsoid_upper=ellipsoid_high, width_ratios=coordinate_ratios,
        box_log_volumes=box_log_volumes, ellipsoid_log_volumes=ellipsoid_log_volumes)
    for name, checksum in frozen.items():
        if digest(root/name) != checksum:
            raise ValueError('Frozen input metadata changed during the pilot')
    report = dict(status='completed_development_pilot', stage='development_only', fresh_final_test_count=0,
        box_calibration=asdict(box_result), ellipsoid_calibration=asdict(ellipsoid_result),
        primary_normalized_integrated_width=float(integrated_ratios.mean()),
        primary_width_reduction_percent=float(100*(1-integrated_ratios.mean())),
        per_state_integrated_width_ratio=dict(zip(names, map(float, integrated_ratios))),
        coordinate_width_ratio=dict(min=float(coordinate_ratios.min()), median=float(np.median(coordinate_ratios)),
            max=float(coordinate_ratios.max()), narrower=int((coordinate_ratios < 1).sum()), total=1200),
        calibrated_error_volume_ratio=float(np.median(volume_ratios)),
        box_error_region=coverage_summary(dev['box_scores'] <= box_result.threshold),
        ellipsoid_error_region=coverage_summary(dev['ellipsoid_scores'] <= ellipsoid_result.threshold),
        box_projection_inclusion=coverage_summary(dev['projection_included']['box']),
        ellipsoid_projection_inclusion=coverage_summary(dev['projection_included']['ellipsoid']),
        box_error_region_failed_indices=np.flatnonzero(dev['box_scores'] > box_result.threshold).tolist(),
        ellipsoid_error_region_failed_indices=np.flatnonzero(dev['ellipsoid_scores'] > ellipsoid_result.threshold).tolist(),
        ellipsoid_full_flowpipe_membership='not checked; projected containment and error-region events reported separately',
        box_score_max_difference_vs_saved_calibration=float(np.max(abs(cal['box_scores']-reference_cal['pca_scores']))),
        box_score_max_difference_vs_saved_development=float(np.max(abs(dev['box_scores']-reference_dev['pca_scores']))),
        timings=dict(calibration_cohort=cal['timings'], development_cohort=dev['timings'],
            support_and_volume_seconds=support_seconds, shared_surrogate_bounds='existing exact bounds reused; no new reachability run'),
        unchanged_components=['all 100 networks', 'all fitted centers', 'all full PCA bases', 'all training-maximum scales', 'all 12 components', 'surrogate extrema'],
        config_sha256=digest(out/'config.json'),
        files={name: digest(out/name) for name in ['scores.npz', 'scores.mat', 'envelopes.npz', 'frozen_radii.json']})
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=root/'output/extensions/ellipsoid_pilot_v1')
    args = parser.parse_args()
    run_pilot(root, args.output)
