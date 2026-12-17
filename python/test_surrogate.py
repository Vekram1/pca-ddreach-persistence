import torch
from surrogate import quantile_loss
import json
import hashlib
import pytest
import numpy as np
from scipy.io import savemat
from surrogate import load_training_segment
from surrogate import SegmentNet


def test_loss_and_gradients_match_hand_calculation():
    predicted = torch.zeros((2, 2), dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[1., 1.], [4., 0.]], dtype=torch.float64)
    alpha = torch.tensor([2., 1.], dtype=torch.float64, requires_grad=True)
    q = torch.tensor(3., dtype=torch.float64, requires_grad=True)
    loss = quantile_loss(predicted, target, alpha, q, delta=.9, penalty=10)
    torch.testing.assert_close(loss, torch.tensor(50.5, dtype=torch.float64))
    loss.backward()
    torch.testing.assert_close(predicted.grad, torch.tensor([[2., 0.], [-18., 0.]], dtype=torch.float64))
    torch.testing.assert_close(q.grad, torch.tensor(-6.5, dtype=torch.float64))
    torch.testing.assert_close(alpha.grad, torch.tensor([34.25,-3.], dtype=torch.float64))


def test_loader_selects_future_time_and_never_reads_calibration(tmp_path):
    states = np.arange(12*101*2).reshape(12,101,2).astype(float)
    x = states[:,0,:]
    path = tmp_path/'train.mat'
    savemat(path, {'samples': {'states': states, 'initial_states': x}})
    manifest = {'status':'complete','training_count':2,'chunks':[
        {'split':'train','file':'train.mat','num_trajectories':2,
         'file_sha256':hashlib.sha256(path.read_bytes()).hexdigest()},
        {'split':'calibration','file':'must-not-be-opened.mat'}]}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    actual_x, actual_y, files = load_training_segment(tmp_path,50)
    np.testing.assert_array_equal(actual_x,x.T)
    np.testing.assert_array_equal(actual_y,states[:,50,:].T)
    assert files == ['train.mat']
    path.write_bytes(b'changed chunk')
    with pytest.raises(ValueError,match='checksum'):
        load_training_segment(tmp_path,50)
    with pytest.raises(ValueError,match='step'):
        load_training_segment(tmp_path,0)


def test_exported_affine_layers_preserve_physical_predictions():
    torch.manual_seed(3)
    net=SegmentNet(np.arange(12),np.arange(1,13),np.ones(12),np.arange(1,13)/10)
    x=np.random.default_rng(2).normal(size=(20,12))
    w=net.physical_weights()
    actual=np.maximum(x@w['W1'].T+w['b1'],0)@w['W2'].T+w['b2']
    with torch.no_grad(): expected=net(torch.tensor(x)).numpy()
    np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-12)
