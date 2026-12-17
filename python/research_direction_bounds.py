"""Certified directional surrogate supports for the frozen verification tasks."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import os
from pathlib import Path
import time
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
import numpy as np
from scipy.io import loadmat
from ddreach_baseline import digest
from exact_relu_bounds import exact_relu_bounds
from research_numerics import directional_model


def step_bounds(step,root,out,config):
    root,out=Path(root),Path(out);target=out/f'step_{step:03d}.json'
    if target.exists():
        result=json.loads(target.read_text())
        if result['config']!=config:raise ValueError('Directional cache configuration changed')
        return result
    protocol=json.loads((root/'configs/research_completion_v1.json').read_text())
    family=root/'output/training/hover_family_v2'
    entry=json.loads((family/'manifest.json').read_text())['segments'][step-1]
    if digest(family/entry['refit_file'])!=entry['refit_sha256']:raise ValueError('Changed frozen network')
    directions=np.array([r['vector'] for r in protocol['verification_directions']])[12:]
    net=directional_model(loadmat(family/entry['refit_file']),directions)
    started=time.perf_counter()
    result=exact_relu_bounds(net,np.r_[np.full(6,-.2),np.zeros(6)],np.r_[np.full(6,.2),np.zeros(6)])
    row=dict(step=step,config=config,lower=result['lower'].tolist(),upper=result['upper'].tolist(),
        solves=result['solves'],wall_seconds=time.perf_counter()-started)
    temporary=target.with_suffix('.partial');temporary.write_text(json.dumps(row,indent=2)+'\n');temporary.replace(target)
    return row


def run(root,workers=2):
    protocol_file=root/'configs/research_completion_v1.json';protocol=json.loads(protocol_file.read_text())
    out=root/protocol['output_folder']/'directional_bounds';out.mkdir(parents=True,exist_ok=True)
    config=dict(protocol_sha256=digest(protocol_file),source_sha256=digest(Path(__file__)),
        numerics_sha256=digest(root/'python/research_numerics.py'),solver_source_sha256=digest(root/'python/exact_relu_bounds.py'))
    started=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        jobs=[executor.submit(step_bounds,k,str(root),str(out),config) for k in range(1,101)]
        for future in as_completed(jobs):
            row=future.result();rows.append(row);print(f"Directional optimization {len(rows)}/100",flush=True)
    rows.sort(key=lambda r:r['step'])
    directions=np.array([r['vector'] for r in protocol['verification_directions']])
    coordinate=np.load(root/'output/reachability/hover_family_v2_exact_milp/bounds.npz')
    lower=np.column_stack([coordinate['lower'],np.vstack([np.zeros((1,len(directions)-12)),[r['lower'] for r in rows]])])
    upper=np.column_stack([coordinate['upper'],np.vstack([np.zeros((1,len(directions)-12)),[r['upper'] for r in rows]])])
    input_lower=np.r_[np.full(6,-.2),np.zeros(6)];input_upper=-input_lower
    lower[0]=np.maximum(directions,0)@input_lower+np.minimum(directions,0)@input_upper
    upper[0]=np.maximum(directions,0)@input_upper+np.minimum(directions,0)@input_lower
    np.savez_compressed(out/'bounds.npz',lower=lower,upper=upper,time=coordinate['time'],directions=directions)
    report=dict(status='complete',config=config,directions=len(directions),future_steps=100,
        new_optimization_count=sum(len(r['solves']) for r in rows),reused_coordinate_optimization_count=2400,
        maximum_absolute_gap=max(s['absolute_gap'] for r in rows for s in r['solves']),
        maximum_witness_error=max(s['witness_error'] for r in rows for s in r['solves']),
        wall_seconds=time.perf_counter()-started,cumulative_step_seconds=sum(r['wall_seconds'] for r in rows),
        bound_choice='global dual bound with outward 1e-8*(1+abs(bound)) padding; numerical solver certificate',
        bounds_sha256=digest(out/'bounds.npz'),step_file_sha256={f"step_{r['step']:03d}.json":digest(out/f"step_{r['step']:03d}.json") for r in rows})
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();print(json.dumps(run(Path(__file__).resolve().parents[1],args.workers),indent=2))
