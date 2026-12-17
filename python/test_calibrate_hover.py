import hashlib
import json

import numpy as np
import pytest
from scipy.io import savemat

from calibrate_hover import calibrate_hover


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path):
    data, family, pca = [tmp_path/name for name in ['data', 'family', 'pca']]
    for folder in [data, family, pca]:
        folder.mkdir()
    x = np.zeros((12, 4))
    x[0] = [-.1, 0, .1, .2]
    mean = np.full((100, 12), .25)
    states = np.broadcast_to(x[:, None, :], (12, 101, 4)).copy()
    states[:, 1:, :] += mean.T[:, :, None]
    states[0, 1, 0] += .5
    states[11, 100, 1] -= 1.
    states[0, 100, 2] += 2.
    states[11, 1, 3] -= 3.
    chunk = data/'cal.mat'
    savemat(chunk, dict(samples=dict(initial_states=x, states=states)))
    manifest = dict(status='complete', training_count=42, calibration_count=4, chunks=[
        dict(split='train', file='TRAINING_MUST_NOT_BE_OPENED.mat', file_sha256='unused'),
        dict(split='calibration', file='cal.mat', file_sha256=digest(chunk), num_trajectories=4),
    ])
    (data/'manifest.json').write_text(json.dumps(manifest))
    records = []
    for q in range(100):
        path = family/f'{q+1:03d}.mat'
        savemat(path, dict(W1=np.vstack([np.eye(12), -np.eye(12)]), b1=np.zeros(24),
                           W2=np.hstack([np.eye(12), -np.eye(12)]), b2=np.zeros(12)))
        records.append(dict(step=q+1, refit_file=path.name, refit_sha256=digest(path)))
    (family/'manifest.json').write_text(json.dumps(dict(status='complete', training_samples=42, segments=records)))
    (family/'config.json').write_text(json.dumps(dict(dataset_manifest_sha256=digest(data/'manifest.json'))))
    np.savez(pca/'geometry.npz', mean=mean, basis=np.broadcast_to(np.eye(12), (100, 12, 12)),
             omega=np.ones((100, 12)), eigenvalues=np.ones((100, 12)),
             origin_axis_scale=np.full((100, 12), 2.), times=np.arange(1, 101)*.05)
    (pca/'manifest.json').write_text(json.dumps(dict(status='complete', calibration_accessed=False,
        dataset_manifest_sha256=digest(data/'manifest.json'),
        family_manifest_sha256=digest(family/'manifest.json'), files={'geometry.npz': digest(pca/'geometry.npz')})))
    return data, family, pca


def test_frozen_pipeline_scores_only_calibration_and_exports_separate_thresholds(tmp_path):
    data, family, pca = fixture(tmp_path)
    frozen = {path: path.read_bytes() for folder in [data, family, pca] for path in folder.iterdir()}
    out = tmp_path/'calibrated'
    report = calibrate_hover(data, family, pca, out, coverage='.4')
    assert report['status'] == 'complete' and report['calibration_count'] == 4
    assert report['pca']['rank'] == report['axis']['rank'] == 3
    assert report['pca']['threshold'] == 2.
    assert report['axis']['threshold'] == 1.125
    assert report['training_accessed'] is False
    scores = np.load(out/'scores.npz')
    np.testing.assert_array_equal(scores['pca_scores'], [.5, 1., 2., 3.])
    np.testing.assert_array_equal(scores['axis_scores'], [.375, .375, 1.125, 1.375])
    assert report['calibration_files'][0]['file'] == 'cal.mat'
    assert all(path.read_bytes() == content for path, content in frozen.items())
    with pytest.raises(FileExistsError):
        calibrate_hover(data, family, pca, out, coverage='.4')


@pytest.mark.parametrize('target', ['model', 'geometry', 'chunk'])
def test_changed_frozen_artifacts_or_calibration_bytes_are_rejected(tmp_path, target):
    data, family, pca = fixture(tmp_path)
    path = {'model': family/'001.mat', 'geometry': pca/'geometry.npz', 'chunk': data/'cal.mat'}[target]
    path.write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='provenance|checksum'):
        calibrate_hover(data, family, pca, tmp_path/'output', coverage='.4')


def test_unattainable_coverage_is_rejected_before_reading_calibration(tmp_path):
    data, family, pca = fixture(tmp_path)
    (data/'cal.mat').unlink()
    with pytest.raises(ValueError, match='no finite sample threshold'):
        calibrate_hover(data, family, pca, tmp_path/'output')
    assert not (tmp_path/'output').exists()
