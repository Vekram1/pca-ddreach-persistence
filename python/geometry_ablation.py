"""Controlled original-axis/PCA by box/ellipsoid development ablation."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import time

for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'

import numpy as np
from scipy.io import loadmat, savemat
from calibration import calibrate_scores
from ddreach_baseline import digest, read_chunk
from ellipsoid_geometry import ellipsoid_scores, ellipsoid_projection_bounds, ellipsoid_log_volume
from evaluate_hover_experiment import coverage_summary
from residual_geometry import ResidualGeometry, residual_scores, projection_bounds

VARIANTS=('axis_box','axis_ellipsoid','pca_box','pca_ellipsoid')


def fit_centered_axis_scales(errors, mean):
    errors,mean=np.asarray(errors,dtype=float),np.asarray(mean,dtype=float)
    if (errors.ndim!=2 or not len(errors) or errors.shape[1:]!=mean.shape
            or not np.isfinite(errors).all() or not np.isfinite(mean).all()):
        raise ValueError('Expected finite residual samples and a matching fixed center')
    return np.abs(errors-mean).max(axis=0)


def four_residual_scores(errors, axis_geometry, pca_geometry):
    if not np.array_equal(axis_geometry.mean,pca_geometry.mean):
        raise ValueError('All four variants must share the same fixed residual center')
    return dict(axis_box=residual_scores(errors,axis_geometry),
        axis_ellipsoid=ellipsoid_scores(errors,axis_geometry),
        pca_box=residual_scores(errors,pca_geometry),
        pca_ellipsoid=ellipsoid_scores(errors,pca_geometry))


def score_development_cohort(dataset, records, models, axes, pca, envelopes=None):
    if len(models)!=100 or len(axes)!=100 or len(pca)!=100 or not records:
        raise ValueError('Expected a nonempty cohort and all 100 frozen model/geometry blocks')
    if any(r['split'] not in ['calibration','evaluation'] for r in records):
        raise ValueError('Only the existing development calibration/evaluation splits may be scored')
    envelopes={} if envelopes is None else envelopes
    values={name:[] for name in VARIANTS};included={name:[] for name in envelopes};initial=[]
    started=time.perf_counter();count=0
    score_seconds={name:0. for name in VARIANTS}
    for record in records:
        x,y=read_chunk(dataset,record)
        current={name:np.zeros(len(x)) for name in VARIANTS}
        for q,net in enumerate(models):
            predicted=np.maximum(x@net['W1'].T+net['b1'].ravel(),0)@net['W2'].T+net['b2'].ravel()
            errors=y[:,q]-predicted
            for name in VARIANTS:
                geometry=axes[q] if name.startswith('axis_') else pca[q]
                clock=time.perf_counter()
                score=ellipsoid_scores(errors,geometry) if name.endswith('ellipsoid') else residual_scores(errors,geometry)
                current[name]=np.maximum(current[name],score)
                score_seconds[name]+=time.perf_counter()-clock
        for name in VARIANTS:
            if not np.isfinite(current[name]).all():raise ValueError('Nonfinite whole-trajectory score')
            values[name].append(current[name])
        if envelopes:
            states=np.concatenate([x[:,None],y],axis=1)
            for name,(lo,hi) in envelopes.items():
                included[name].append(((states>=lo-1e-9)&(states<=hi+1e-9)).all(axis=(1,2)))
        initial.append(x);count+=len(x)
        print(f"Scored all four variants on {count} {record['split']} development trajectories.",flush=True)
    return dict(scores={name:np.concatenate(rows) for name,rows in values.items()},initial_states=np.concatenate(initial),
        projection_included={name:np.concatenate(rows) for name,rows in included.items()},
        wall_seconds=time.perf_counter()-started,score_seconds=score_seconds)


def run(root,out):
    root,out=Path(root).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError(out)
    pilot=root/'output/extensions/ellipsoid_pilot_v1'
    pilot_report=json.loads((pilot/'report.json').read_text());pilot_config=json.loads((pilot/'config.json').read_text())
    if pilot_report['status']!='completed_development_pilot' or digest(pilot/'config.json')!=pilot_report['config_sha256']:
        raise ValueError('Incomplete pilot or changed configuration')
    frozen=dict(pilot_config['frozen_inputs'])
    for path in [pilot/'report.json',pilot/'scores.npz',pilot/'envelopes.npz']:
        frozen[str(path.relative_to(root))]=digest(path)
    for name,expected in pilot_report['files'].items():
        if digest(pilot/name)!=expected:raise ValueError('Changed pilot artifact')
    for name,expected in frozen.items():
        if digest(root/name)!=expected:raise ValueError('Changed frozen input')
    family=root/'output/training/hover_family_v2';pca_folder=root/'output/pca/hover_family_v2'
    data=root/'data/generated/hover_exp1_v1';eval_data=root/'data/generated/hover_exp1_evaluation_v1'
    fm=json.loads((family/'manifest.json').read_text());gm=json.loads((pca_folder/'manifest.json').read_text())
    manifest=json.loads((data/'manifest.json').read_text());eval_manifest=json.loads((eval_data/'manifest.json').read_text())
    if (gm['family_manifest_sha256']!=digest(family/'manifest.json') or gm['dataset_manifest_sha256']!=digest(data/'manifest.json')
            or gm['files']['geometry.npz']!=digest(pca_folder/'geometry.npz')
            or [r['step'] for r in fm['segments']]!=list(range(1,101))):
        raise ValueError('Frozen fit provenance mismatch')
    models=[]
    for record in fm['segments']:
        path=(family/record['refit_file']).resolve()
        if not path.is_relative_to(family) or digest(path)!=record['refit_sha256']:
            raise ValueError('Frozen surrogate checksum/path mismatch')
        models.append(loadmat(path))
    with np.load(pca_folder/'geometry.npz') as z:g={name:z[name].copy() for name in z.files}
    if g['mean'].shape!=(100,12) or g['basis'].shape!=(100,12,12):raise ValueError('Unexpected frozen dimensions')
    sources=[Path(__file__),*[Path(__file__).with_name(name) for name in [
        'residual_geometry.py','ellipsoid_geometry.py','calibration.py','ddreach_baseline.py','evaluate_hover_experiment.py']]]
    config=dict(date='2026-11-13',stage='development_only',variants=list(VARIANTS),fresh_final_test_count=0,
        center='same frozen training mean for all four variants',
        scale_rule='coordinatewise maximum absolute centered training residual, in each coordinate frame',
        data_counts=dict(training=42000,development_calibration=20000,development_evaluation=30000),
        pca_basis='all 12 frozen directions',axis_basis='12D identity',coverage='0.9999',shift='0',
        original_2024_baseline_reproduced=False,
        primary_metric='mean of per-state integrated widths normalized by frozen PCA-box integrated widths',
        frozen_inputs=frozen,source_sha256={path.name:digest(path) for path in sources})
    out.mkdir(parents=True);(out/'source').mkdir()
    for path in sources:shutil.copy2(path,out/'source'/path.name)
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    # Fit original-axis scales from training only, before opening calibration files.
    started=time.perf_counter();axis_scales=np.zeros((100,12));training_count=0;train_files=[]
    for record in manifest['chunks']:
        if record['split']!='train':continue
        x,y=read_chunk(data,record)
        for q,net in enumerate(models):
            predicted=np.maximum(x@net['W1'].T+net['b1'].ravel(),0)@net['W2'].T+net['b2'].ravel()
            axis_scales[q]=np.maximum(axis_scales[q],fit_centered_axis_scales(y[:,q]-predicted,g['mean'][q]))
        training_count+=len(x);train_files.append(record['file'])
    if training_count!=42000 or np.any(axis_scales<=0):raise ValueError('Invalid training count or original-axis scale')
    scale_difference=float(np.max(abs(axis_scales-g['centered_axis_scale'])))
    np.testing.assert_allclose(axis_scales,g['centered_axis_scale'],atol=1e-12,rtol=0)
    fitting_seconds=time.perf_counter()-started
    np.savez_compressed(out/'geometry.npz',mean=g['mean'],pca_basis=g['basis'],pca_scales=g['omega'],axis_scales=axis_scales)
    savemat(out/'geometry.mat',dict(mean=g['mean'].T,pca_basis=g['basis'].transpose(1,2,0),pca_scales=g['omega'].T,axis_scales=axis_scales.T))
    pca=[ResidualGeometry(g['mean'][q],g['basis'][q],g['eigenvalues'][q],g['omega'][q]) for q in range(100)]
    axes=[ResidualGeometry(g['mean'][q],np.eye(12),np.ones(12),axis_scales[q]) for q in range(100)]
    cal=score_development_cohort(data,[r for r in manifest['chunks'] if r['split']=='calibration'],models,axes,pca)
    radii={name:calibrate_scores(cal['scores'][name],'.9999','0') for name in VARIANTS}
    if any(r.sample_count!=20000 or r.rank!=20000 for r in radii.values()):raise ValueError('Unexpected calibration count/rank')
    previous_scores=np.load(pilot/'scores.npz')
    for name,reference in [('pca_box','calibration_box'),('pca_ellipsoid','calibration_ellipsoid')]:
        np.testing.assert_allclose(cal['scores'][name],previous_scores[reference],atol=1e-10,rtol=0)
    (out/'frozen_radii.json').write_text(json.dumps({name:asdict(r) for name,r in radii.items()},indent=2)+'\n')
    exact=root/'output/reachability/hover_family_v2_exact_milp'
    er=json.loads((exact/'report.json').read_text())
    if er['bounds_sha256']!=digest(exact/'bounds.npz'):raise ValueError('Changed surrogate extrema')
    with np.load(exact/'bounds.npz') as z:lo,hi,times=[z[name].copy() for name in ['lower','upper','time']]
    envelopes={};log_volumes={}
    for name in VARIANTS:
        lower,upper=lo.copy(),hi.copy();volumes=[];frame=axes if name.startswith('axis_') else pca
        for q,geometry in enumerate(frame):
            radius=radii[name].threshold
            if name.endswith('ellipsoid'):
                a,b=ellipsoid_projection_bounds(geometry,np.eye(12),radius);volumes.append(ellipsoid_log_volume(geometry,radius))
            else:
                a,b=projection_bounds(geometry,np.eye(12),radius);volumes.append(float(np.log(2*radius*geometry.omega).sum()))
            lower[q+1]+=a;upper[q+1]+=b
        envelopes[name]=(lower,upper);log_volumes[name]=np.array(volumes)
    old=np.load(pilot/'envelopes.npz')
    for name,prefix in [('pca_box','box'),('pca_ellipsoid','ellipsoid')]:
        for side,actual in zip(['lower','upper'],envelopes[name]):
            np.testing.assert_allclose(actual,old[prefix+'_'+side],atol=1e-12,rtol=0)
    dev=score_development_cohort(eval_data,eval_manifest['chunks'],models,axes,pca,envelopes)
    if len(dev['scores']['pca_box'])!=30000:raise ValueError('Unexpected development evaluation count')
    for name,reference in [('pca_box','development_box'),('pca_ellipsoid','development_ellipsoid')]:
        np.testing.assert_allclose(dev['scores'][name],previous_scores[reference],atol=1e-10,rtol=0)
    np.savez_compressed(out/'scores.npz',**{f'calibration_{k}':v for k,v in cal['scores'].items()},
        **{f'development_{k}':v for k,v in dev['scores'].items()},**{f'projection_{k}':v for k,v in dev['projection_included'].items()})
    savemat(out/'scores.mat',dict(**{f'calibration_{k}':v[:,None] for k,v in cal['scores'].items()},
        **{f'development_{k}':v[:,None] for k,v in dev['scores'].items()}))
    np.savez_compressed(out/'envelopes.npz',time=times,**{k+'_'+side:value for k,vals in envelopes.items() for side,value in zip(['lower','upper'],vals)},
        **{k+'_log_volume':v for k,v in log_volumes.items()})
    integrals={k:np.trapezoid(upper-lower,times,axis=0) for k,(lower,upper) in envelopes.items()}
    state_names=['x','y','z','u','v','w','roll','pitch','yaw','p','q','r'];metrics={}
    for name in VARIANTS:
        ratios=integrals[name]/integrals['pca_box'];volume_ratios=np.exp(log_volumes[name]-log_volumes['pca_box'])
        metrics[name]=dict(calibration=asdict(radii[name]),normalized_integrated_width=float(ratios.mean()),
            per_state_integrated_width_ratio=dict(zip(state_names,map(float,ratios))),
            median_12d_error_volume_ratio=float(np.median(volume_ratios)),
            error_volume_ratio_range=[float(volume_ratios.min()),float(volume_ratios.max())],
            error_region_inclusion=coverage_summary(dev['scores'][name]<=radii[name].threshold),
            projection_inclusion=coverage_summary(dev['projection_included'][name]),
            error_region_failed_indices=np.flatnonzero(dev['scores'][name]>radii[name].threshold).tolist())
    contrasts={}
    for label,numerator,denominator in [('pca_effect_in_boxes','pca_box','axis_box'),('pca_effect_in_ellipsoids','pca_ellipsoid','axis_ellipsoid'),
        ('ellipsoid_effect_in_axes','axis_ellipsoid','axis_box'),('ellipsoid_effect_in_pca','pca_ellipsoid','pca_box')]:
        ratios=integrals[numerator]/integrals[denominator]
        contrasts[label]=dict(mean_per_state_integrated_width_ratio=float(ratios.mean()),
            median_error_volume_ratio=float(np.median(np.exp(log_volumes[numerator]-log_volumes[denominator]))))
    for name,expected in frozen.items():
        if digest(root/name)!=expected:raise ValueError('Frozen artifact changed during ablation')
    report=dict(status='completed_development_ablation',stage='development_only',fresh_final_test_count=0,
        training_count=training_count,training_files=train_files,axis_scale_max_difference_vs_cached_training_fit=scale_difference,
        metrics=metrics,controlled_contrasts=contrasts,shared_center=True,all_12_components_retained=True,
        joint_flowpipe_membership='not computed for new variants; error-region and projected inclusion reported separately',
        timings=dict(axis_scale_training_fit_seconds=fitting_seconds,calibration_wall_seconds=cal['wall_seconds'],
            development_wall_seconds=dev['wall_seconds'],calibration_score_seconds=cal['score_seconds'],development_score_seconds=dev['score_seconds']),
        pca_score_max_difference_vs_prior_pilot=float(max(np.max(abs(dev['scores']['pca_box']-previous_scores['development_box'])),
            np.max(abs(dev['scores']['pca_ellipsoid']-previous_scores['development_ellipsoid'])))),
        config_sha256=digest(out/'config.json'),files={name:digest(out/name) for name in ['geometry.npz','geometry.mat','scores.npz','scores.mat','envelopes.npz','frozen_radii.json']})
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=root/'output/extensions/geometry_ablation_v1')
    args=parser.parse_args();run(root,args.output)
