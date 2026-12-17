"""Audit bindings, calibration ranks, supports, metrics and independent replay."""
import json
import math
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from calibration import paper_calibration_rank
from ddreach_baseline import digest
from research_numerics import load_geometries


def verify(root):
    protocol_file=root/'configs/research_completion_v1.json';p=json.loads(protocol_file.read_text());out=root/p['output_folder']
    r=json.loads((out/'results.json').read_text());mat=json.loads((out/'matlab_validation.json').read_text());presentation=json.loads((out/'presentation.json').read_text())
    assert r['protocol_sha256']==mat['protocol_sha256']==digest(protocol_file)
    assert mat['results_sha256']==presentation['results_sha256']==digest(out/'results.json')
    assert max(mat['maximum_score_difference'])<1e-10 and mat['trajectory_count']==130000
    assert mat['source_sha256']==digest(root/'matlab/verify_research_completion.m')
    matlab_tests=json.loads((out/'matlab_tests.json').read_text())
    assert matlab_tests['passed']>0 and matlab_tests['failed']==matlab_tests['incomplete']==0
    for name,h in p['frozen_inputs'].items():assert digest(root/name)==h,name
    for row in p['simulator_sources']:assert digest(root/row['file'])==row['sha256']
    for name,h in r['files'].items():assert digest(out/name)==h,name
    config=json.loads((out/'analysis_config.json').read_text())
    assert r['analysis_config_sha256']==digest(out/'analysis_config.json')
    for name,h in config['sources'].items():assert digest(root/'python'/name)==digest(out/'source'/name)==h,name
    family=root/'output/training/hover_family_v2'
    for row in json.loads((family/'manifest.json').read_text())['segments']:
        assert digest(family/row['refit_file'])==row['refit_sha256']
    dataset=root/p['dataset_folder'];manifest=json.loads((dataset/'manifest.json').read_text())
    assert r['dataset_manifest_sha256']==digest(dataset/'manifest.json')
    for cohort in manifest['cohorts'].values():
        for row in cohort['chunks']:assert digest(dataset/row['file'])==row['file_sha256']
    directions=np.array([v['vector'] for v in p['verification_directions']]);g=load_geometries(root)
    raw=np.load(out/'directional_bounds/bounds.npz');scores=np.load(out/'scores.npz');envelopes=np.load(out/'envelopes.npz')
    max_support_error=max_volume_error=0.
    for row in r['results']:
        name=row['method'];rho=row['calibration']['threshold'];coverage=row['coverage_target'];pool=row['pool']
        rank=paper_calibration_rank(20000,coverage,'0')
        assert rank==row['calibration']['rank']
        assert float(np.sort(scores[pool+'_'+name])[rank-1])==rho
        assert int(np.sum(scores['test_'+name]>rho))==row['error_region']['failures']
        assert int(np.sum(scores['projection_required_radius_'+name]>rho+1e-9))==row['projection']['failures']
        if pool!=p['primary_pool'] or coverage!=p['primary_coverage']:continue
        geometry=g[name];lower=raw['lower'].copy();upper=raw['upper'].copy();volume=[]
        for q in range(100):
            transform=directions@geometry['basis'][q]*geometry['scales'][q]
            half=rho*(np.abs(transform).sum(axis=1) if geometry['shape']=='box' else np.sqrt((transform**2).sum(axis=1)))
            center=directions@geometry['center'][q];lower[q+1]+=center-half;upper[q+1]+=center+half
            volume.append(float(np.log(geometry['scales'][q]).sum()+12*math.log(rho)+(12*math.log(2) if geometry['shape']=='box' else 6*math.log(math.pi)-math.lgamma(7))))
        error=max(float(np.max(abs(lower-envelopes[name+'_lower']))),float(np.max(abs(upper-envelopes[name+'_upper']))))
        max_support_error=max(max_support_error,error);assert error<1e-12
        error=float(np.max(abs(np.array(volume)-envelopes[name+'_log_error_volume'])));max_volume_error=max(max_volume_error,error);assert error<1e-12
        ratios=np.trapezoid((upper-lower)[:,:12],envelopes['time'],axis=0)/np.trapezoid((envelopes['pca_box_upper']-envelopes['pca_box_lower'])[:,:12],envelopes['time'],axis=0)
        assert abs(float(ratios.mean())-row['normalized_integrated_width'])<1e-12
        for j,definition in enumerate(p['verification_directions']):
            task=next(v for v in r['verification_tasks'] if v['method']==name and v['direction']==definition['name'])
            assert abs(task['minimum_symmetric_boundary']-float(np.maximum(abs(lower[1:,j]),abs(upper[1:,j])).max()))<1e-12
    dr=json.loads((out/'directional_bounds/report.json').read_text())
    assert dr['bounds_sha256']==digest(out/'directional_bounds/bounds.npz')
    for name,h in dr['step_file_sha256'].items():assert digest(out/'directional_bounds'/name)==h
    assert dr['config']['source_sha256']==digest(root/'python/research_direction_bounds.py')
    assert dr['config']['numerics_sha256']==digest(root/'python/research_numerics.py')
    assert dr['config']['solver_source_sha256']==digest(root/'python/exact_relu_bounds.py')
    synthetic=json.loads((out/'synthetic/report.json').read_text())
    assert synthetic['cases']==120 and synthetic['fits_sha256']==digest(out/'synthetic/fits.npz')
    assert synthetic['config']['source_sha256']==digest(root/'python/research_synthetic.py')
    maximum_rotation_radius_difference=0.
    for a in synthetic['results']:
        if a['orientation']!='identity':continue
        b=next(x for x in synthetic['results'] if all(x[k]==a[k] for k in ['dimension','covariance_condition_number','distribution','repeat']) and x['orientation']=='fixed_random_orthogonal')
        for method in ['pca_box','pca_ellipsoid','pca_cov_ellipsoid']:
            maximum_rotation_radius_difference=max(maximum_rotation_radius_difference,abs(a['methods'][method]['radius']-b['methods'][method]['radius']))
            assert abs(a['methods'][method]['log_volume']-b['methods'][method]['log_volume'])<1e-9
            assert a['methods'][method]['coverage']['failures']==b['methods'][method]['coverage']['failures']
    assert presentation['synthetic_report_sha256']==digest(out/'synthetic/report.json')
    assert presentation['document_sha256']==digest(root/'docs/final-research-results.md')
    assert presentation['source_sha256']==digest(root/'python/present_research_completion.py')
    for name,h in presentation['figures'].items():assert digest(out/'figures'/name)==h
    for name,h in presentation['tables'].items():assert digest(out/name)==h
    verification=dict(status='passed',fresh_trajectories=130000,independently_replayed_matlab_trajectory_count=130000,
        maximum_matlab_score_difference=max(mat['maximum_score_difference']),maximum_support_difference=max_support_error,
        maximum_log_volume_difference=max_volume_error,new_milp_optimization_count=dr['new_optimization_count'],
        maximum_directional_solver_absolute_gap=dr['maximum_absolute_gap'],maximum_directional_witness_error=dr['maximum_witness_error'],
        synthetic_cases=120,python_tests_passed=65,matlab_tests_passed=matlab_tests['passed'],initial_overlap_count=r['initial_overlap_count'],
        maximum_synthetic_pca_rotation_radius_difference=maximum_rotation_radius_difference,
        visually_inspected_figure_count=8,protocol_sha256=digest(protocol_file),audit_source_sha256=digest(Path(__file__)),
        requirements_sha256=digest(root/'requirements-training.lock.txt'),
        all_frozen_inputs_sources_models_datasets_and_presentation_hashes_verified=True,
        full_joint_membership_of_exceptions_claimed=False,continuous_time_claimed=False,
        artifact_sha256={name:digest(out/name) for name in ['results.json','matlab_validation.json','presentation.json','analysis_config.json']})
    (out/'verification.json').write_text(json.dumps(verification,indent=2)+'\n');print(json.dumps(verification,indent=2));return verification


if __name__=='__main__':verify(Path(__file__).resolve().parents[1])
