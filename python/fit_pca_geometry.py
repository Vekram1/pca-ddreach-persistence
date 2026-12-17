"""Fit full-basis training-residual PCA using the frozen refitted family."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time

for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[name] = '1'

import numpy as np
import scipy
from scipy.io import loadmat, savemat
from family_training import load_training_family
from residual_geometry import (fit_residual_geometry, transform_residuals,
    reconstruct_residuals, residual_scores, projection_area)

STATE_NAMES = ['x','y','z','u','v','w','roll','pitch','yaw','p','q','r']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def log_volume(half_widths):
    return float(np.log(2*half_widths).sum()) if np.all(half_widths>0) else None


def volume_ratio(first,second):
    return float(np.exp(first-second)) if first is not None and second is not None else None


def fit_training_geometries(dataset,family,out,plot_sample_count=2048):
    dataset,family,out = Path(dataset).resolve(),Path(family).resolve(),Path(out).resolve()
    model_manifest = json.loads((family/'manifest.json').read_text())
    model_config = json.loads((family/'config.json').read_text())
    data_manifest_hash = digest(dataset/'manifest.json')
    if model_manifest['status']!='complete' or [r['step'] for r in model_manifest['segments']]!=list(range(1,101)):
        raise ValueError('A complete 100-step surrogate family is required')
    if model_config['dataset_manifest_sha256']!=data_manifest_hash:
        raise ValueError('The surrogate family was trained on a different dataset manifest')
    models = []
    for record in model_manifest['segments']:
        path = (family/record['refit_file']).resolve()
        if not path.is_relative_to(family) or digest(path)!=record['refit_sha256']:
            raise ValueError('Surrogate export checksum/path mismatch')
        net = loadmat(path)
        if net['W1'].shape!=(24,12) or net['W2'].shape!=(12,24):
            raise ValueError('Unexpected surrogate architecture')
        models.append(net)
    if plot_sample_count<1:
        raise ValueError('Plot sample count must be positive')
    out.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__),root/'python/residual_geometry.py',root/'python/family_training.py',
        root/'python/surrogate.py',root/'configs/hover_residual_pca.json']
    (out/'source').mkdir()
    for path in sources:
        shutil.copy2(path,out/'source'/path.name)
    config = dict(schema_version=1,stage='training_residual_geometry_only',
        source_sha256={p.name:digest(p) for p in sources},
        dataset_manifest_sha256=data_manifest_hash,family_manifest_sha256=digest(family/'manifest.json'),
        model_files=[dict(step=r['step'],file=r['refit_file'],sha256=r['refit_sha256']) for r in model_manifest['segments']],
        numpy_version=np.__version__,scipy_version=scipy.__version__,python_version=platform.python_version(),
        state_names=STATE_NAMES,calibration_accessed=False)
    write_json(out/'config.json',config)
    started = time.perf_counter()
    x,targets,files = load_training_family(dataset)
    count = len(x)
    if count!=model_manifest['training_samples']:
        raise ValueError('Family training count and trajectory count differ')
    plot_indices = np.sort(np.random.default_rng(20261102).choice(count,min(plot_sample_count,count),replace=False))
    check_indices = np.arange(min(16,count))
    samples = np.empty((len(plot_indices),100,12))
    check_errors = np.empty((len(check_indices),100,12))
    check_principal = np.empty_like(check_errors)
    scores = np.zeros(count)
    geometries = []; covariances = []; origin_scales = []; centered_scales = []; metrics = []
    for q,net in enumerate(models):
        predicted = np.maximum(x@net['W1'].T+net['b1'].ravel(),0)@net['W2'].T+net['b2'].ravel()
        errors = targets[:,q,:]-predicted
        geometry = fit_residual_geometry(errors)
        centered = errors-geometry.mean
        principal = transform_residuals(errors,geometry)
        covariance = centered.T@centered/count
        pc_covariance = principal.T@principal/count
        std = np.sqrt(np.maximum(np.diag(covariance),0))
        pc_std = np.sqrt(np.maximum(np.diag(pc_covariance),0))
        correlation = np.divide(covariance,std[:,None]*std[None,:],
            out=np.zeros_like(covariance),where=std[:,None]*std[None,:]>0)
        pc_correlation = np.divide(pc_covariance,pc_std[:,None]*pc_std[None,:],
            out=np.zeros_like(covariance),where=pc_std[:,None]*pc_std[None,:]>0)
        pair_values = np.triu(np.abs(correlation),k=1)
        pair = np.unravel_index(np.argmax(pair_values),pair_values.shape)
        origin = np.abs(errors).max(0); axis = np.abs(centered).max(0)
        pca_half = np.abs(geometry.basis)@geometry.omega
        eig_total = geometry.eigenvalues.sum()
        explained = geometry.eigenvalues/eig_total if eig_total>0 else np.zeros(12)
        row_scores = residual_scores(errors,geometry)
        reconstruction_error = float(np.max(np.abs(reconstruct_residuals(principal,geometry)-errors)))
        orthogonality_error = float(np.max(np.abs(geometry.basis.T@geometry.basis-np.eye(12))))
        if reconstruction_error>1e-10 or orthogonality_error>1e-12 or row_scores.max()>1+1e-12:
            raise RuntimeError('Fitted PCA failed reconstruction, orthogonality, or training enclosure checks')
        log_pca,log_axis,log_origin = map(log_volume,[geometry.omega,axis,origin])
        pair_axis_area = float(4*axis[pair[0]]*axis[pair[1]])
        xy_axis_area = float(4*axis[0]*axis[1])
        ratios = np.divide(pca_half,axis,out=np.ones_like(axis),where=axis>0)
        metric = dict(step=q+1,time_seconds=(q+1)*.05,training_samples=count,
            explained_variance_ratio=explained.tolist(),
            components_for_90_percent=int(np.searchsorted(np.cumsum(explained),.9)+1) if eig_total>0 else 0,
            components_for_99_percent=int(np.searchsorted(np.cumsum(explained),.99)+1) if eig_total>0 else 0,
            numerical_rank=int((geometry.eigenvalues>12*np.finfo(float).eps*geometry.eigenvalues.max()).sum()),
            zero_scale_count=int((geometry.omega==0).sum()),
            max_absolute_state_correlation=float(pair_values[pair]),
            strongest_pair=list(map(int,pair)),strongest_pair_names=[STATE_NAMES[j] for j in pair],
            strongest_signed_correlation=float(correlation[pair]),
            residual_mean=geometry.mean.tolist(),residual_std=std.tolist(),
            mean_over_std=np.divide(geometry.mean,std,out=np.zeros_like(std),where=std>0).tolist(),
            pca_to_centered_axis_volume_ratio=volume_ratio(log_pca,log_axis),
            pca_to_origin_axis_volume_ratio=volume_ratio(log_pca,log_origin),
            pca_to_centered_axis_coordinate_width_ratio=ratios.tolist(),
            strongest_pair_projected_area_ratio=projection_area(geometry,pair)/pair_axis_area if pair_axis_area>0 else None,
            xy_projected_area_ratio=projection_area(geometry,[0,1])/xy_axis_area if xy_axis_area>0 else None,
            max_absolute_principal_correlation=float(np.max(np.abs(pc_correlation-np.diag(np.diag(pc_correlation))))),
            max_reconstruction_error=reconstruction_error,orthogonality_error=orthogonality_error,
            training_score_max=float(row_scores.max()))
        scores = np.maximum(scores,row_scores)
        samples[:,q,:] = errors[plot_indices]
        check_errors[:,q,:] = errors[check_indices]
        check_principal[:,q,:] = principal[check_indices]
        geometries.append(geometry); covariances.append(covariance)
        origin_scales.append(origin); centered_scales.append(axis); metrics.append(metric)
        if (q+1)%20==0:
            print(f'Fitted {q+1}/100 residual geometries.',flush=True)
    arrays = dict(mean=np.stack([g.mean for g in geometries]),basis=np.stack([g.basis for g in geometries]),
        eigenvalues=np.stack([g.eigenvalues for g in geometries]),omega=np.stack([g.omega for g in geometries]),
        covariance=np.stack(covariances),origin_axis_scale=np.stack(origin_scales),
        centered_axis_scale=np.stack(centered_scales),steps=np.arange(1,101),times=np.arange(1,101)*.05)
    np.savez_compressed(out/'geometry.npz',**arrays)
    np.savez_compressed(out/'plot_samples.npz',errors=samples,training_indices=plot_indices)
    np.save(out/'training_scores.npy',scores)
    savemat(out/'geometry.mat',dict(mean=arrays['mean'].T,basis=arrays['basis'].transpose(1,2,0),
        omega=arrays['omega'].T,eigenvalues=arrays['eigenvalues'].T,
        covariance=arrays['covariance'].transpose(1,2,0),steps=arrays['steps'],times=arrays['times'],
        check_errors=check_errors.transpose(2,1,0),check_principal=check_principal.transpose(2,1,0),
        check_scores=scores[check_indices,None],training_count=count))
    report = dict(status='fitted_training_geometry',segment_count=100,coordinates_per_segment=12,
        training_count=count,training_files=files,calibration_accessed=False,
        covariance_denominator=count,all_principal_directions_retained=True,
        training_score_quantiles={str(p):float(np.quantile(scores,p)) for p in [0,.5,.9,.99,.9999,1]},
        runtime_seconds=time.perf_counter()-started,segments=metrics)
    write_json(out/'report.json',report)
    artifacts = {p.name:digest(p) for p in out.iterdir() if p.is_file()}
    write_json(out/'manifest.json',dict(status='complete',calibration_accessed=False,
        dataset_manifest_sha256=data_manifest_hash,family_manifest_sha256=config['family_manifest_sha256'],
        files=artifacts))
    print(f'Training-only PCA fit complete: {count} trajectories, 100 full 12D bases.',flush=True)
    return report


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=root/'data/generated/hover_exp1_v1')
    parser.add_argument('--family',type=Path,default=root/'output/training/hover_family_v2')
    parser.add_argument('--output',type=Path,default=root/'output/pca/hover_family_v2')
    args = parser.parse_args()
    fit_training_geometries(args.dataset,args.family,args.output)


if __name__=='__main__':
    main()
