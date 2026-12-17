"""Held-out whole-trajectory coverage for frozen PCA-DDReach and DDReach."""
import hashlib
import json
import os
from pathlib import Path
import time

for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[key] = '1'

import numpy as np
from scipy.io import loadmat
from scipy.stats import beta
from residual_geometry import ResidualGeometry, residual_scores
from ddreach_baseline import load_author_model, predict_fine, axis_scores, read_chunk


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def coverage_summary(included, confidence=.95):
    included = np.asarray(included)
    if included.ndim != 1 or included.dtype != np.bool_ or not len(included) or confidence != .95:
        raise ValueError('Expected a nonempty boolean trajectory vector at confidence .95')
    n, successes = len(included), int(included.sum())
    failures = n-successes
    lower = float(beta.ppf(.025, successes, failures+1)) if successes else 0.
    upper = float(beta.ppf(.975, successes+1, failures)) if failures else 1.
    failure_upper = float(beta.ppf(.95, failures+1, successes)) if successes else 1.
    return dict(trajectories=n, failures=failures, coverage=successes/n,
                two_sided_95_coverage_interval=[lower, upper], one_sided_95_failure_upper=failure_upper)


def finalize_evaluation_dataset(root):
    root = Path(root)
    folder = root/'data/generated/hover_exp1_evaluation_v1'
    old = json.loads((root/'data/generated/hover_exp1_v1/manifest.json').read_text())
    forbidden = {r['seed'] for r in old['chunks']}
    chunks, configs = [], []
    for part in range(1, 5):
        sub = folder/f'part_{part:02d}'
        manifest = json.loads((sub/'manifest.json').read_text())
        config = json.loads((sub/'config.json').read_text())
        if manifest['status'] != 'complete' or manifest['config_sha256'] != digest(sub/'config.json'):
            raise ValueError('Incomplete evaluation part')
        if (config['family_manifest_sha256'] != digest(root/'output/training/hover_family_v2/manifest.json')
                or config['calibration_report_sha256'] != digest(root/'output/calibration/hover_family_v2_delta_0.9999_tau_0/report.json')):
            raise ValueError('Evaluation data was not generated for these frozen fits')
        configs.append(dict(file=f'part_{part:02d}/config.json', sha256=digest(sub/'config.json')))
        for record in manifest['chunks']:
            if record['seed'] in forbidden or record['split'] != 'evaluation':
                raise ValueError('Evaluation seed or split overlap')
            chunks.append({**record, 'file': f"part_{part:02d}/{record['file']}"})
    if sum(r['num_trajectories'] for r in chunks) != 30000 or len({r['seed'] for r in chunks}) != len(chunks):
        raise ValueError('Evaluation counts/seeds do not match the frozen plan')
    manifest = dict(status='complete', role='evaluation', evaluation_count=30000, configs=configs, chunks=chunks)
    path = folder/'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Changed evaluation manifest')
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    return folder, manifest


def evaluate(root, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    dataset, manifest = finalize_evaluation_dataset(root)
    family = root/'output/training/hover_family_v2'
    pca = root/'output/pca/hover_family_v2'
    cal = root/'output/calibration/hover_family_v2_delta_0.9999_tau_0'
    baseline = root/'output/baseline/ddreach_author_checkpoint'
    fm = json.loads((family/'manifest.json').read_text())
    gm = json.loads((pca/'manifest.json').read_text())
    cr = json.loads((cal/'report.json').read_text())
    br = json.loads((baseline/'report.json').read_text())
    if cr['family_manifest_sha256'] != digest(family/'manifest.json') or gm['files']['geometry.npz'] != digest(pca/'geometry.npz'):
        raise ValueError('Changed frozen PCA fit')
    models=[]
    for record in fm['segments']:
        path=family/record['refit_file']
        if digest(path) != record['refit_sha256']:
            raise ValueError('Changed frozen model')
        models.append(loadmat(path))
    g = np.load(pca/'geometry.npz')
    geometries = [ResidualGeometry(g['mean'][q], g['basis'][q], g['eigenvalues'][q], g['omega'][q]) for q in range(100)]
    bcal = np.load(baseline/'calibration.npz')
    if digest(baseline/'calibration.npz') != br['files']['calibration.npz']:
        raise ValueError('Changed frozen baseline calibration')
    weights, biases, _ = load_author_model(root/'output/reference/baseline_audit')
    bconfig = json.loads((baseline/'config.json').read_text())
    if digest(root/'output/reference/baseline_audit/Main_network_Quad_stochasticsystem.mat') != bconfig['model_sha256']:
        raise ValueError('Changed author checkpoint')
    scores, base_scores, initial = [], [], []
    minimum, maximum = np.full((101, 12), np.inf), np.full((101, 12), -np.inf)
    started=time.perf_counter()
    fixtures = []
    count=0
    for record in manifest['chunks']:
        x, y = read_chunk(dataset, record)
        states = np.concatenate([x[:,None], y], axis=1)
        local=np.zeros(len(x))
        for q, net in enumerate(models):
            predicted=np.maximum(x @ net['W1'].T + net['b1'].ravel(),0) @ net['W2'].T + net['b2'].ravel()
            local=np.maximum(local,residual_scores(y[:,q]-predicted,geometries[q]))
        base=axis_scores(y-predict_fine(x,weights,biases),bcal['scales'])
        scores.append(local);base_scores.append(base);initial.append(x)
        minimum=np.minimum(minimum,states.min(0));maximum=np.maximum(maximum,states.max(0))
        if count==0:
            fixtures = dict(initial=x[:32], states=states[:32])
        count+=len(x)
        print(f'Evaluated {count}/30000 fresh trajectories.',flush=True)
    scores,base_scores,initial=np.concatenate(scores),np.concatenate(base_scores),np.concatenate(initial)
    if len(np.unique(initial,axis=0))!=30000:
        raise ValueError('Duplicate evaluation initial states')
    # Exact duplicate detection against all fitting and calibration initial states.
    prior=[]
    old_folder=root/'data/generated/hover_exp1_v1'
    old_manifest=json.loads((old_folder/'manifest.json').read_text())
    for record in old_manifest['chunks']:
        x,_=read_chunk(old_folder,record);prior.append(x)
    if len(np.unique(np.concatenate([initial,*prior]),axis=0))!=92000:
        raise ValueError('Evaluation initial states overlap fitting/calibration data')
    pca_radius,base_radius=cr['pca']['threshold'],br['calibration']['threshold']
    out.mkdir(parents=True)
    np.savez_compressed(out/'scores.npz',pca_scores=scores,baseline_scores=base_scores,
        initial_states=initial,empirical_lower=minimum,empirical_upper=maximum)
    np.savez_compressed(out/'fixtures.npz',**fixtures)
    report=dict(status='complete',evaluation_count=count,initial_state_overlap_count=0,
        model_or_geometry_changes=False,calibration_changes=False,
        pca_error_region=coverage_summary(scores<=pca_radius),
        baseline_error_region=coverage_summary(base_scores<=base_radius),
        pca_threshold=pca_radius,baseline_threshold=base_radius,
        pca_failed_indices=np.flatnonzero(scores>pca_radius).tolist(),
        baseline_failed_indices=np.flatnonzero(base_scores>base_radius).tolist(),
        pca_score_quantiles={str(q):float(np.quantile(scores,q)) for q in [.5,.9,.99,.9999,1]},
        runtime_seconds=time.perf_counter()-started,
        scope='whole-trajectory residual-region inclusion; sufficient for inflated flowpipe inclusion, not direct joint star-membership enumeration',
        dataset_manifest_sha256=digest(dataset/'manifest.json'),family_manifest_sha256=digest(family/'manifest.json'),
        geometry_manifest_sha256=digest(pca/'manifest.json'),calibration_report_sha256=digest(cal/'report.json'),
        baseline_report_sha256=digest(baseline/'report.json'),source_sha256=digest(Path(__file__)),
        scores_sha256=digest(out/'scores.npz'))
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    evaluate(root,root/'output/evaluation/hover_experiment1_v1')
