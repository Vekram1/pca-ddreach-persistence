"""Fresh paired evaluation and repeated calibration of preregistered methods."""
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import time
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
import numpy as np
from scipy.io import loadmat,savemat
from calibration import calibrate_scores
from ddreach_baseline import digest,read_chunk
from evaluate_hover_experiment import coverage_summary
from research_numerics import load_geometries,score_error_paths,error_supports


def finalize_data(root,protocol):
    folder=root/protocol['dataset_folder'];protocol_hash=digest(root/'configs/research_completion_v1.json')
    old=[]
    for previous in ['hover_exp1_v1','hover_exp1_evaluation_v1']:
        old+=json.loads((root/'data/generated'/previous/'manifest.json').read_text())['chunks']
    forbidden={r['seed'] for r in old};seeds=set();cohorts={}
    for plan in protocol['cohorts']:
        chunks=[]
        for part in range(1,5):
            sub=folder/plan['name']/f'part_{part:02d}'
            config=json.loads((sub/'config.json').read_text());m=json.loads((sub/'manifest.json').read_text())
            if (m['status']!='complete' or m['protocol_sha256']!=protocol_hash
                    or m['config_sha256']!=digest(sub/'config.json') or config['protocol_sha256']!=protocol_hash
                    or config['cohort']!=plan['name'] or config['part']!=part or config['role']!=plan['role']):
                raise ValueError('Changed or incomplete fresh dataset part')
            for index,r in enumerate(m['chunks']):
                if (r['seed'] in forbidden|seeds or r['seed']!=plan['seed_bases'][part-1]+index+1
                        or r['protocol_sha256']!=protocol_hash or r['split']!=plan['role']):
                    raise ValueError('Seed reuse or changed data allocation')
                seeds.add(r['seed']);chunks.append({**r,'file':f"{plan['name']}/part_{part:02d}/{r['file']}"})
        if sum(r['num_trajectories'] for r in chunks)!=plan['count']:raise ValueError('Wrong cohort size')
        cohorts[plan['name']]=dict(role=plan['role'],count=plan['count'],chunks=chunks)
    result=dict(status='complete',protocol_sha256=protocol_hash,cohorts=cohorts,total_count=sum(c['count'] for c in cohorts.values()))
    target=folder/'manifest.json'
    if target.exists() and json.loads(target.read_text())!=result:raise ValueError('Fresh manifest changed')
    target.write_text(json.dumps(result,indent=2)+'\n');return folder,result


def score_cohort(folder,cohort,models,geometries,directional=None):
    scores={k:[] for k in geometries};initials=[];projection={k:[] for k in geometries};directional_scores={k:[] for k in geometries}
    empirical_lower=empirical_upper=None;started=time.perf_counter();count=0
    if directional is not None:
        directions=directional['directions']
        unit={k:error_supports(**g,directions=directions,radius=1.) for k,g in geometries.items()}
    for record in cohort['chunks']:
        x,y=read_chunk(folder,record);prediction=np.empty_like(y)
        for q,net in enumerate(models):prediction[:,q]=np.maximum(x@net['W1'].T+net['b1'].ravel(),0)@net['W2'].T+net['b2'].ravel()
        errors=y-prediction
        for k,g in geometries.items():scores[k].append(score_error_paths(errors,**g))
        if directional is not None:
            values=np.einsum('ntd,jd->ntj',y,directions)
            low,high=values.min(axis=0),values.max(axis=0)
            empirical_lower=low if empirical_lower is None else np.minimum(empirical_lower,low)
            empirical_upper=high if empirical_upper is None else np.maximum(empirical_upper,high)
            for k,(a,b) in unit.items():
                middle=(a+b)/2;half=(b-a)/2
                if np.any(half<=0):raise ValueError('Degenerate directional error support')
                required=np.maximum((values-directional['upper'][None,1:]-middle)/half,
                    (directional['lower'][None,1:]+middle-values)/half)
                projection[k].append(np.maximum(0,required[:,:,:12].max(axis=(1,2))))
                directional_scores[k].append(np.maximum(0,required.max(axis=(1,2))))
        initials.append(x);count+=len(x);print(f"Scored {count}/{cohort['count']} {cohort['role']} trajectories",flush=True)
    return dict(scores={k:np.concatenate(v) for k,v in scores.items()},initial=np.concatenate(initials),
        projection_required_radius={k:np.concatenate(v) for k,v in projection.items() if v},
        directional_required_radius={k:np.concatenate(v) for k,v in directional_scores.items() if v},
        empirical_lower=empirical_lower,empirical_upper=empirical_upper,wall_seconds=time.perf_counter()-started)


def run(root):
    protocol_file=root/'configs/research_completion_v1.json';p=json.loads(protocol_file.read_text());out=root/p['output_folder'];out.mkdir(exist_ok=True)
    if (out/'results.json').exists():raise FileExistsError(out/'results.json')
    for name,h in p['frozen_inputs'].items():
        if digest(root/name)!=h:raise ValueError('Frozen input changed: '+name)
    sources=['research_suite.py','research_numerics.py','calibration.py','residual_geometry.py','ellipsoid_geometry.py','ddreach_baseline.py','evaluate_hover_experiment.py']
    config=dict(protocol_sha256=digest(protocol_file),sources={n:digest(root/'python'/n) for n in sources})
    if (out/'analysis_config.json').exists() and json.loads((out/'analysis_config.json').read_text())!=config:raise ValueError('Analysis source changed')
    (out/'analysis_config.json').write_text(json.dumps(config,indent=2)+'\n');(out/'source').mkdir(exist_ok=True)
    for n in sources:shutil.copy2(root/'python'/n,out/'source'/n)
    dataset,manifest=finalize_data(root,p);geometries=load_geometries(root)
    family=root/'output/training/hover_family_v2';fm=json.loads((family/'manifest.json').read_text());models=[]
    for row in fm['segments']:
        if digest(family/row['refit_file'])!=row['refit_sha256']:raise ValueError('Frozen model changed')
        models.append(loadmat(family/row['refit_file']))
    dr=json.loads((out/'directional_bounds/report.json').read_text())
    if dr['bounds_sha256']!=digest(out/'directional_bounds/bounds.npz') or dr['config']['protocol_sha256']!=digest(protocol_file):raise ValueError('Directional bounds changed')
    directional=np.load(out/'directional_bounds/bounds.npz');times=directional['time'];directions=directional['directions']
    results=[];arrays={};all_initial=[];radii={};timings={};coverages=[p['primary_coverage'],*p['secondary_coverages']]
    for pool in [r['name'] for r in p['cohorts'] if r['role']=='calibration']:
        scored=score_cohort(dataset,manifest['cohorts'][pool],models,geometries)
        timings[pool]=scored['wall_seconds'];all_initial.append(scored['initial'])
        for k in geometries:arrays[pool+'_'+k]=scored['scores'][k]
        radii[pool]={coverage:{k:asdict(calibrate_scores(scored['scores'][k],coverage,p['shift'])) for k in geometries} for coverage in coverages}
    # All methods and all calibration radii are frozen before test trajectories are read.
    (out/'frozen_radii.json').write_text(json.dumps(radii,indent=2)+'\n')
    test=score_cohort(dataset,manifest['cohorts']['test'],models,geometries,directional)
    all_initial.append(test['initial']);timings['test']=test['wall_seconds']
    for k in geometries:
        arrays['test_'+k]=test['scores'][k]
        arrays['projection_required_radius_'+k]=test['projection_required_radius'][k]
        arrays['directional_required_radius_'+k]=test['directional_required_radius'][k]
    arrays['initial_states']=np.concatenate(all_initial);arrays['empirical_directional_lower']=test['empirical_lower'];arrays['empirical_directional_upper']=test['empirical_upper']
    old=[]
    for previous in ['hover_exp1_v1','hover_exp1_evaluation_v1']:
        directory=root/'data/generated'/previous
        for record in json.loads((directory/'manifest.json').read_text())['chunks']:
            x,_=read_chunk(directory,record);old.append(x)
    combined=np.concatenate([arrays['initial_states'],*old]);overlap=len(combined)-len(np.unique(combined,axis=0))
    if overlap:raise ValueError('Overlapping initial states across old/fresh data or calibration/test pools')
    geometry_arrays={k+'_'+field:g[field] for k,g in geometries.items() for field in ['center','basis','scales']}
    np.savez_compressed(out/'geometries.npz',**geometry_arrays)
    savemat(out/'geometries.mat',geometry_arrays)
    np.savez_compressed(out/'scores.npz',**arrays)
    savemat(out/'scores.mat',{k:v for k,v in arrays.items() if k.startswith('calibration_') or k.startswith('test_')})
    envelope_arrays=dict(time=times,directions=directions);task_rows=[]
    for pool,by_coverage in radii.items():
        for coverage,cal in by_coverage.items():
            envelope={};volumes={};integrals={}
            for k,g in geometries.items():
                rho=cal[k]['threshold'];a,b=error_supports(**g,directions=directions,radius=rho)
                lower=directional['lower'].copy();upper=directional['upper'].copy();lower[1:]+=a;upper[1:]+=b
                envelope[k]=(lower,upper);integrals[k]=np.trapezoid((upper-lower)[:,:12],times,axis=0)
                volumes[k]=np.log(g['scales']).sum(axis=1)+12*math.log(rho)
                volumes[k]+=12*math.log(2) if g['shape']=='box' else 6*math.log(math.pi)-math.lgamma(7)
                if pool==p['primary_pool'] and coverage==p['primary_coverage']:
                    envelope_arrays[k+'_lower']=lower;envelope_arrays[k+'_upper']=upper;envelope_arrays[k+'_log_error_volume']=volumes[k]
            for k,g in geometries.items():
                rho=cal[k]['threshold'];width_ratios=integrals[k]/integrals['pca_box']
                row=dict(pool=pool,coverage_target=coverage,method=k,calibration=cal[k],
                    normalized_integrated_width=float(width_ratios.mean()),per_state_integrated_width_ratio=width_ratios.tolist(),
                    median_error_volume_ratio=float(np.median(np.exp(volumes[k]-volumes['pca_box']))),
                    error_region=coverage_summary(test['scores'][k]<=rho),
                    projection=coverage_summary(test['projection_required_radius'][k]<=rho+1e-9),
                    directional_outer_region=coverage_summary(test['directional_required_radius'][k]<=rho+1e-9),
                    error_region_failed_indices=np.flatnonzero(test['scores'][k]>rho).tolist())
                results.append(row)
                if pool==p['primary_pool'] and coverage==p['primary_coverage']:
                    lower,upper=envelope[k];base_lower,base_upper=envelope['pca_box']
                    for j,definition in enumerate(p['verification_directions']):
                        # Maximum over recorded future times: symmetric slab |a^T state|<=b.
                        critical=float(np.maximum(abs(lower[1:,j]),abs(upper[1:,j])).max())
                        base_critical=float(np.maximum(abs(base_lower[1:,j]),abs(base_upper[1:,j])).max())
                        future_width=np.trapezoid(upper[:,j]-lower[:,j],times)
                        base_width=np.trapezoid(base_upper[:,j]-base_lower[:,j],times)
                        task_rows.append(dict(method=k,direction=definition['name'],group=definition['group'],
                            minimum_symmetric_boundary=critical,pca_box_boundary=base_critical,
                            boundary_ratio=critical/base_critical,integrated_support_width_ratio=float(future_width/base_width),
                            empirical_max_abs=float(np.maximum(abs(test['empirical_lower'][:,j]),abs(test['empirical_upper'][:,j])).max())))
    np.savez_compressed(out/'envelopes.npz',**envelope_arrays)
    report=dict(status='complete',date='2026-11-24',stage='fresh_final_evaluation',protocol_sha256=digest(protocol_file),
        analysis_config_sha256=digest(out/'analysis_config.json'),dataset_manifest_sha256=digest(dataset/'manifest.json'),
        fresh_calibration_count=100000,independent_calibration_pools=5,fresh_test_count=30000,initial_overlap_count=overlap,
        primary_pool=p['primary_pool'],primary_coverage=p['primary_coverage'],primary_method=p['primary_method'],
        primary_comparator=p['primary_comparator'],results=results,verification_tasks=task_rows,timings=timings,
        joint_flowpipe_membership='not resolved for residual-region exceptions; projection/directional tests are necessary outer-region checks',
        uncertainty='individual exact binomial intervals; shared test trajectories across methods/pools; no simultaneous coverage or conditional-coverage claim',
        files={n:digest(out/n) for n in ['geometries.npz','geometries.mat','scores.npz','scores.mat','frozen_radii.json','envelopes.npz']})
    for name,h in p['frozen_inputs'].items():
        if digest(root/name)!=h:raise ValueError('Frozen baseline changed during analysis')
    temporary=out/'results.partial.json'
    temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');temporary.replace(out/'results.json')
    print(json.dumps(dict(status=report['status'],fresh_calibration_count=100000,fresh_test_count=30000),indent=2));return report


if __name__=='__main__':run(Path(__file__).resolve().parents[1])
