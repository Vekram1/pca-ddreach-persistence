"""Controlled correlation, rotation and tail experiments, using frozen budgets."""
import json
import math
import os
from pathlib import Path
import time
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
import numpy as np
from calibration import calibrate_scores
from ddreach_baseline import digest
from evaluate_hover_experiment import coverage_summary
from residual_geometry import fit_residual_geometry
from research_numerics import score_error_paths,error_supports


def run(root):
    protocol_file=root/'configs/research_completion_v1.json';protocol=json.loads(protocol_file.read_text());plan=protocol['synthetic']
    out=root/protocol['output_folder']/'synthetic'
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);rows=[];fits={};started=time.perf_counter()
    config=dict(protocol_sha256=digest(protocol_file),source_sha256=digest(Path(__file__)),numerics_sha256=digest(root/'python/research_numerics.py'))
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    for d in plan['dimensions']:
        for condition in plan['condition_numbers']:
            for distribution in plan['distributions']:
                for repeat in range(plan['replicates']):
                    seed=plan['seed']+d*100000+condition*100+repeat+(0 if distribution=='gaussian' else 50000)
                    rng=np.random.default_rng(seed)
                    n=plan['training_count']+plan['calibration_count']+plan['test_count']
                    base=rng.standard_normal((n,d))
                    if distribution=='student_t5':base/=np.sqrt(rng.chisquare(5,size=(n,1))/3)
                    scale=np.sqrt(np.geomspace(1,1/condition,d));base*=scale
                    rotation=np.linalg.qr(rng.standard_normal((d,d)))[0]
                    for orientation in plan['orientations']:
                        errors=base if orientation=='identity' else base@rotation.T
                        train=errors[:plan['training_count']];cal=errors[plan['training_count']:plan['training_count']+plan['calibration_count']]
                        test=errors[-plan['test_count']:];g=fit_residual_geometry(train)
                        axis_scale=np.abs(train-g.mean).max(axis=0);identity=np.eye(d)
                        case=f'd{d}_c{condition}_{distribution}_r{repeat}_{orientation}'
                        fits[case+'_mean']=g.mean;fits[case+'_basis']=g.basis;fits[case+'_scales']=g.omega
                        fits[case+'_eigenvalues']=g.eigenvalues;fits[case+'_axis_scales']=axis_scale
                        methods={name:dict(center=g.mean[None],basis=(identity if name.startswith('axis') else g.basis)[None],
                            scales=(np.sqrt(g.eigenvalues) if name=='pca_cov_ellipsoid' else axis_scale if name.startswith('axis') else g.omega)[None],
                            shape='box' if name.endswith('box') else 'ellipsoid') for name in protocol['methods']}
                        measures={}
                        for name,geometry in methods.items():
                            cal_scores=score_error_paths(cal[:,None],**geometry);test_scores=score_error_paths(test[:,None],**geometry)
                            radius=calibrate_scores(cal_scores,plan['coverage'],'0')
                            lo,hi=error_supports(**geometry,directions=identity,radius=radius.threshold)
                            log_volume=float(np.log(geometry['scales']).sum()+d*math.log(radius.threshold))
                            log_volume+=d*math.log(2) if geometry['shape']=='box' else d/2*math.log(math.pi)-math.lgamma(d/2+1)
                            measures[name]=dict(radius=radius.threshold,widths=(hi-lo).ravel().tolist(),log_volume=log_volume,
                                coverage=coverage_summary(test_scores<=radius.threshold))
                        for name,value in measures.items():
                            value['normalized_mean_width']=float(np.mean(np.array(value['widths'])/measures['pca_box']['widths']))
                            value['volume_ratio']=float(np.exp(value['log_volume']-measures['pca_box']['log_volume']))
                        rows.append(dict(case=case,dimension=d,covariance_condition_number=condition,distribution=distribution,
                            repeat=repeat,seed=seed,orientation=orientation,methods=measures))
                        if d==2 and condition==100 and distribution=='gaussian' and repeat==0:
                            fits[case+'_illustration_points']=test[:1000]
                    print(f'Synthetic d={d}, condition={condition}, {distribution}, repeat={repeat+1} complete',flush=True)
    np.savez_compressed(out/'fits.npz',**fits)
    report=dict(status='complete',config=config,cases=len(rows),results=rows,wall_seconds=time.perf_counter()-started,
        fits_sha256=digest(out/'fits.npz'),interpretation='single-time artificial residual models; paired rotations share underlying random samples; not a second dynamical benchmark')
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report


if __name__=='__main__':run(Path(__file__).resolve().parents[1])
