"""Behavior checks for full-data refits, resumption, and split isolation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.io import loadmat, savemat

from family_training import FamilySettings, load_training_family, run_family, select_checkpoint_epoch


def make_dataset(folder):
    folder.mkdir()
    rng = np.random.default_rng(14)
    x = np.vstack([rng.uniform(-.2,.2,(6,20)),np.zeros((6,20))])
    states = np.empty((12,101,20))
    states[:,0,:] = x
    for step in range(1,101):
        states[:,step,:] = x + step*.01 + rng.normal(0,.001,(12,20))
    path = folder/'train.mat'
    savemat(path,{'samples':dict(initial_states=x,states=states)})
    manifest = dict(status='complete',training_count=20,chunks=[
        dict(split='train',file='train.mat',num_trajectories=20,
             file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        dict(split='calibration',file='MUST_NOT_BE_OPENED.mat')])
    (folder/'manifest.json').write_text(json.dumps(manifest))
    return x.T,states[:,1:,:].transpose(2,1,0)


def test_epoch_policy_uses_normalized_rmse_and_earliest_tie():
    # Noisy extreme-tail errors favor the untrained network; average
    # state-normalized prediction quality favors trained epoch 2.
    history = [dict(epoch=i,validation_score=tail,validation_normalized_rmse=rmse)
        for i,tail,rmse in [(0,3.9,1.01),(1,4.2,.9),(2,4.3,.7),(3,4.0,.8),(4,4.1,.7)]]
    assert select_checkpoint_epoch(history)==2


def test_family_loader_reads_correct_times_and_excludes_calibration(tmp_path):
    expected_x,expected_y = make_dataset(tmp_path/'data')
    x,y,files = load_training_family(tmp_path/'data')
    np.testing.assert_array_equal(x,expected_x)
    np.testing.assert_array_equal(y,expected_y)
    assert files == ['train.mat']
    (tmp_path/'data/train.mat').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='checksum'):
        load_training_family(tmp_path/'data')


def test_refit_uses_all_samples_and_selected_epoch_and_resume_is_exact(tmp_path):
    x,_ = make_dataset(tmp_path/'data')
    settings = FamilySettings(epochs=4,validation_count=4,batch_size=4)
    out = tmp_path/'family'
    first = run_family(tmp_path/'data',out,settings,steps=[1],workers=1)
    assert first['completed_segments']==1 and first['status']=='partial'
    folder = out/'segments/001'
    result = json.loads((folder/'result.json').read_text())
    history = json.loads((folder/'selection/history.json').read_text())
    chosen = min(history,key=lambda row:row['validation_normalized_rmse'])['epoch']
    assert result['selected_epoch']==chosen
    assert result['selection_fit_samples']==16 and result['selection_validation_samples']==4
    assert result['refit_samples']==20 and result['refit_epochs']==chosen
    assert result['selection_metric']=='validation_normalized_rmse'
    assert result['best_selection_score']==history[chosen]['validation_normalized_rmse']
    indices = np.load(out/'split_indices.npz')
    np.testing.assert_array_equal(np.sort(np.r_[indices['fit'],indices['validation']]),np.arange(20))
    checkpoint = torch.load(folder/'refit/checkpoint.pt',weights_only=True)
    np.testing.assert_allclose(checkpoint['model']['x_mean'].numpy(),x.mean(0),atol=1e-15)
    assert checkpoint['training_samples']==20 and checkpoint['epochs']==chosen
    fixture = loadmat(folder/'refit/surrogate.mat')
    actual = np.maximum(fixture['check_inputs']@fixture['W1'].T+fixture['b1'].ravel(),0)@fixture['W2'].T+fixture['b2'].ravel()
    np.testing.assert_allclose(actual,fixture['check_predictions'],atol=1e-12,rtol=1e-12)
    before = {p.relative_to(folder):p.read_bytes() for p in folder.rglob('*') if p.is_file()}
    # An interrupted staging directory must not count as a completed model.
    stale = out/'segments/.002.partial.interrupted'; stale.mkdir(); (stale/'junk').write_text('incomplete')
    second = run_family(tmp_path/'data',out,settings,steps=[1,2],workers=1)
    assert second['completed_segments']==2 and not second['calibration_accessed']
    assert all((folder/name).read_bytes()==data for name,data in before.items())
    assert all(row['refit_samples']==20 for row in second['segments'])
    with pytest.raises(ValueError,match='configuration'):
        run_family(tmp_path/'data',out,FamilySettings(epochs=5,validation_count=4,batch_size=4),steps=[1],workers=1)
    (folder/'refit/surrogate.mat').write_bytes(b'changed')
    with pytest.raises(ValueError,match='checksum'):
        run_family(tmp_path/'data',out,settings,steps=[1],workers=1)


def test_parallel_training_reproduces_serial_models(tmp_path):
    make_dataset(tmp_path/'data')
    settings = FamilySettings(epochs=2,validation_count=4,batch_size=4)
    run_family(tmp_path/'data',tmp_path/'serial',settings,steps=[1,2],workers=1)
    run_family(tmp_path/'data',tmp_path/'parallel',settings,steps=[1,2],workers=2)
    for step in [1,2]:
        a = loadmat(tmp_path/f'serial/segments/{step:03d}/refit/surrogate.mat')
        b = loadmat(tmp_path/f'parallel/segments/{step:03d}/refit/surrogate.mat')
        for name in ['W1','b1','W2','b2','q','alpha']:
            np.testing.assert_array_equal(a[name],b[name])
