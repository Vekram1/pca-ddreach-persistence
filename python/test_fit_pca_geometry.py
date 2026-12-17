import hashlib
import json

import numpy as np
import pytest
from scipy.io import savemat

from fit_pca_geometry import fit_training_geometries
from residual_geometry import ResidualGeometry, transform_residuals
from test_family_training import make_dataset


def test_fitting_uses_frozen_exports_and_only_training_trajectories(tmp_path):
    x,targets = make_dataset(tmp_path/'data')
    family = tmp_path/'family'; family.mkdir()
    records = []
    for step in range(1,101):
        path = family/f'{step:03d}.mat'
        savemat(path,dict(W1=np.vstack([np.eye(12),-np.eye(12)]),b1=np.zeros(24),
            W2=np.hstack([np.eye(12),-np.eye(12)]),b2=np.full(12,step*.01)))
        records.append(dict(step=step,refit_file=path.name,
            refit_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    manifest = dict(status='complete',training_samples=20,segments=records)
    (family/'manifest.json').write_text(json.dumps(manifest))
    (family/'config.json').write_text(json.dumps(dict(dataset_manifest_sha256=
        hashlib.sha256((tmp_path/'data/manifest.json').read_bytes()).hexdigest())))
    out = tmp_path/'pca'
    result = fit_training_geometries(tmp_path/'data',family,out,plot_sample_count=8)
    assert result['training_count']==20 and not result['calibration_accessed']
    assert result['training_files']==['train.mat']
    assert result['all_principal_directions_retained']
    fitted = np.load(out/'geometry.npz')
    assert fitted['basis'].shape==(100,12,12)
    expected = targets-(x[:,None,:]+np.arange(1,101)[None,:,None]*.01)
    np.testing.assert_allclose(fitted['mean'],expected.mean(0),atol=1e-14)
    for step in [1,50,100]:
        q = step-1
        geometry = ResidualGeometry(fitted['mean'][q],fitted['basis'][q],fitted['eigenvalues'][q],fitted['omega'][q])
        rotated = transform_residuals(expected[:,q,:],geometry)
        np.testing.assert_allclose(fitted['omega'][q],np.abs(rotated).max(0),atol=1e-14)
    assert np.max(np.load(out/'training_scores.npy'))==pytest.approx(1.)
    with pytest.raises(FileExistsError):
        fit_training_geometries(tmp_path/'data',family,out)
    (family/'010.mat').write_bytes(b'changed frozen model')
    with pytest.raises(ValueError,match='checksum'):
        fit_training_geometries(tmp_path/'data',family,tmp_path/'corrupt')
