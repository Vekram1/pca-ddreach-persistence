"""Compute globally optimized coordinate bounds of all frozen hover surrogates."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time

for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[key] = '1'

import numpy as np
from scipy.io import loadmat, savemat
from exact_relu_bounds import exact_relu_bounds


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compute_step(step, root, out):
    root, out = Path(root), Path(out)
    family = root/'output/training/hover_family_v2'
    manifest = json.loads((family/'manifest.json').read_text())
    record = manifest['segments'][step-1]
    path = family/record['refit_file']
    if digest(path) != record['refit_sha256']:
        raise ValueError('Changed frozen surrogate')
    output = out/f'step_{step:03d}.json'
    if output.exists():
        saved = json.loads(output.read_text())
        if saved['model_sha256'] != record['refit_sha256']:
            raise ValueError('Changed cached model')
        return saved
    started = time.perf_counter()
    net = loadmat(path)
    lo, hi = np.r_[np.full(6, -.2), np.zeros(6)], np.r_[np.full(6, .2), np.zeros(6)]
    result = exact_relu_bounds(net, lo, hi)
    # Independent forward fixtures must lie in the globally optimized ranges.
    x = net['check_inputs']
    y = np.maximum(x @ net['W1'].T + net['b1'].ravel(), 0) @ net['W2'].T + net['b2'].ravel()
    if np.any(y < result['lower']-1e-7) or np.any(y > result['upper']+1e-7):
        raise ValueError('A direct evaluation exceeds the optimized bounds')
    saved = dict(step=step, model_sha256=record['refit_sha256'], lower=result['lower'].tolist(),
                 upper=result['upper'].tolist(), solves=result['solves'], wall_seconds=time.perf_counter()-started)
    temporary = output.with_suffix('.partial')
    temporary.write_text(json.dumps(saved, indent=2, allow_nan=False)+'\n')
    temporary.replace(output)
    return saved


def run(root, out, workers=4):
    root, out = Path(root).resolve(), Path(out).resolve()
    config = dict(method='exact ReLU MILP coordinate optimization', solver='SciPy/HiGHS',
        family_manifest_sha256=digest(root/'output/training/hover_family_v2/manifest.json'),
        geometry_manifest_sha256=digest(root/'output/pca/hover_family_v2/manifest.json'),
        sources={name: digest(root/'python'/name) for name in ['compute_exact_hover_bounds.py', 'exact_relu_bounds.py']},
        mip_relative_gap=0, bound_choice='global dual bound with 1e-8*(1+abs(bound)) outward padding',
        explicit_star_union_constructed=False)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text()) != config:
            raise ValueError('Exact-bound cache configuration changed')
    else:
        (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    started = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        jobs = [executor.submit(compute_step, k, str(root), str(out)) for k in range(1, 101)]
        for job in as_completed(jobs):
            row = job.result(); rows.append(row)
            print(f"Optimized step {row['step']:03d}: {len(rows)}/100 complete.", flush=True)
    rows.sort(key=lambda r: r['step'])
    lower = np.vstack([np.r_[np.full(6, -.2), np.zeros(6)], [r['lower'] for r in rows]])
    upper = np.vstack([np.r_[np.full(6, .2), np.zeros(6)], [r['upper'] for r in rows]])
    np.savez_compressed(out/'bounds.npz', lower=lower, upper=upper, time=np.arange(101)*.05)
    savemat(out/'bounds.mat', dict(lower=lower.T, upper=upper.T, time=np.arange(101)*.05))
    report = dict(status='complete', model_count=100, method=config['method'], solver=config['solver'],
        family_manifest_sha256=config['family_manifest_sha256'], geometry_manifest_sha256=config['geometry_manifest_sha256'],
        sources=config['sources'], explicit_star_union_constructed=False, input_partition_count=1,
        optimization_count=sum(len(r['solves']) for r in rows),
        max_absolute_solver_gap=max(s['absolute_gap'] for r in rows for s in r['solves']),
        max_witness_error=max(s['witness_error'] for r in rows for s in r['solves']),
        cumulative_model_seconds=sum(r['wall_seconds'] for r in rows), wall_seconds=time.perf_counter()-started,
        bounds_sha256=digest(out/'bounds.npz'), mat_bounds_sha256=digest(out/'bounds.mat'),
        segment_files={f"step_{r['step']:03d}.json": digest(out/f"step_{r['step']:03d}.json") for r in rows})
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=root/'output/reachability/hover_family_v2_exact_milp')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    result = run(root, args.output, args.workers)
    print(json.dumps({k: result[k] for k in ['status', 'optimization_count', 'max_absolute_solver_gap', 'wall_seconds']}, indent=2))
