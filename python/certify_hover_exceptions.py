"""Certify PCA flowpipe inclusion beyond the sufficient residual-score event."""
import json
from pathlib import Path
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'
import numpy as np
from scipy.io import loadmat,savemat
from ddreach_baseline import read_chunk,digest
from residual_geometry import ResidualGeometry,residual_scores
from certify_error_box_membership import error_box_witness


def certify(root):
    root=Path(root).resolve();folder=root/'output/evaluation/hover_experiment1_v1'
    report=json.loads((folder/'report.json').read_text())
    data=root/'data/generated/hover_exp1_evaluation_v1'
    manifest=json.loads((data/'manifest.json').read_text())
    g=np.load(root/'output/pca/hover_family_v2/geometry.npz')
    cr=json.loads((root/'output/calibration/hover_family_v2_delta_0.9999_tau_0/report.json').read_text())
    family=root/'output/training/hover_family_v2'
    fm=json.loads((family/'manifest.json').read_text())
    failed=sorted(set(report['pca_failed_indices']+report['baseline_failed_indices']))
    targets=[];initial=[]
    for index in failed:
        offset=0
        for entry in manifest['chunks']:
            if offset<=index<offset+entry['num_trajectories']:
                x,y=read_chunk(data,entry)
                targets.append(y[index-offset]);initial.append(x[index-offset]);break
            offset+=entry['num_trajectories']
    certificates=[]
    for index in report['pca_failed_indices']:
        row=failed.index(index);checks=[]
        for q,record in enumerate(fm['segments']):
            path=family/record['refit_file']
            if digest(path)!=record['refit_sha256']:
                raise ValueError('Changed frozen model')
            net=loadmat(path)
            geometry=ResidualGeometry(g['mean'][q],g['basis'][q],g['eigenvalues'][q],g['omega'][q])
            x=initial[row];pred=net['W2']@np.maximum(net['W1']@x+net['b1'].ravel(),0)+net['b2'].ravel()
            score=residual_scores((targets[row][q]-pred)[None],geometry)[0]
            if score>cr['pca']['threshold']:
                witness=error_box_witness(net,np.r_[np.full(6,-.2),np.zeros(6)],np.r_[np.full(6,.2),np.zeros(6)],
                    targets[row][q],geometry,cr['pca']['threshold'])
                checks.append(dict(step=q+1,original_score=float(score),**witness))
        certificates.append(dict(trajectory_index=index,included=all(c['included'] for c in checks),additional_checks=checks))
    savemat(folder/'exception_trajectories.mat',dict(indices=np.array(failed),targets=np.array(targets).transpose(2,1,0),
        initial=np.array(initial).T,baseline_failed_indices=np.array(report['baseline_failed_indices'])))
    result=dict(status='complete',certificates=certificates,flowpipe_included=30000-sum(not x['included'] for x in certificates),
        scope='Cartesian product of per-segment exact neural images plus the PCA error boxes',
        evaluation_report_sha256=digest(folder/'report.json'),source_sha256=digest(Path(__file__)),
        witness_solver_sha256=digest(Path(__file__).with_name('certify_error_box_membership.py')))
    (folder/'pca_membership_certificates.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],flowpipe_included=result['flowpipe_included']),indent=2))
    return result


if __name__=='__main__':
    certify(Path(__file__).resolve().parents[1])
