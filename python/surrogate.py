"""Reference training components for the assumed segmented 2024 objective."""
import torch
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def quantile_loss(predicted, target, alpha, q, delta=0.9999, penalty=1e6):
    if predicted.shape != target.shape or predicted.ndim != 2 or predicted.shape[1] != alpha.numel():
        raise ValueError('Prediction/target shapes and alpha coordinates must match')
    if predicted.numel() == 0 or not 0 < delta < 1 or penalty <= 0:
        raise ValueError('Invalid loss settings or empty batch')
    residual = (alpha * (target - predicted).abs()).amax(dim=1)
    pinball = (delta * torch.relu(residual - q) + (1-delta) * torch.relu(q-residual)).sum()
    return penalty * pinball + q * alpha.reciprocal().sum()


def load_training_segment(folder, step):
    if not 1 <= step <= 100:
        raise ValueError('Future step must be between 1 and 100')
    folder = Path(folder)
    manifest = json.loads((folder/'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Dataset is incomplete')
    xs, ys, files = [], [], []
    for record in manifest['chunks']:
        if record['split'] != 'train':
            continue
        filename = folder/record['file']
        if hashlib.sha256(filename.read_bytes()).hexdigest() != record['file_sha256']:
            raise ValueError(f'Chunk checksum mismatch: {filename}')
        data = loadmat(filename,simplify_cells=True)['samples']
        n = record['num_trajectories']
        x = np.asarray(data['initial_states']).reshape(12,n)
        states = np.asarray(data['states']).reshape(12,101,n)
        xs.append(x.T.copy())
        ys.append(states[:,step,:].T.copy())
        files.append(record['file'])
    x, y = np.concatenate(xs), np.concatenate(ys)
    if len(x) != manifest['training_count'] or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Invalid training samples/count')
    return x,y,files


class SegmentNet(torch.nn.Module):
    def __init__(self, x_mean, x_scale, y_mean, y_scale):
        super().__init__()
        for name, value in [('x_mean',x_mean),('x_scale',x_scale),('y_mean',y_mean),('y_scale',y_scale)]:
            self.register_buffer(name,torch.as_tensor(value,dtype=torch.float64))
        self.hidden = torch.nn.Linear(12,24,dtype=torch.float64)
        self.output = torch.nn.Linear(24,12,dtype=torch.float64)

    def forward(self,x):
        return self.output(torch.relu(self.hidden((x-self.x_mean)/self.x_scale)))*self.y_scale+self.y_mean

    def physical_weights(self):
        w1 = self.hidden.weight.detach().numpy()/self.x_scale.numpy()[None,:]
        b1 = self.hidden.bias.detach().numpy()-w1@self.x_mean.numpy()
        w2 = self.y_scale.numpy()[:,None]*self.output.weight.detach().numpy()
        b2 = self.y_scale.numpy()*self.output.bias.detach().numpy()+self.y_mean.numpy()
        return dict(W1=w1,b1=b1,W2=w2,b2=b2)
