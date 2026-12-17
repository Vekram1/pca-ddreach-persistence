import json
import numpy as np
import pytest
from scipy.io import loadmat, savemat

from ellipsoid_pilot import score_cohort
from residual_geometry import ResidualGeometry
from test_calibrate_hover import fixture, digest


def test_cohort_reader_scores_all_times_with_frozen_geometry_and_only_requested_split(tmp_path):
    data, family, pca = fixture(tmp_path)
    samples = loadmat(data/'cal.mat', simplify_cells=True)['samples']
    samples['states'][0, 1, 0] = samples['initial_states'][0, 0]+.25+.3
    samples['states'][1, 1, 0] = samples['initial_states'][1, 0]+.25+.4
    savemat(data/'cal.mat', dict(samples=samples))
    manifest = json.loads((data/'manifest.json').read_text())
    record = manifest['chunks'][1]
    record['file_sha256'] = digest(data/'cal.mat')
    models = [loadmat(family/f'{q+1:03d}.mat') for q in range(100)]
    geometries = [ResidualGeometry(np.full(12, .25), np.eye(12), np.ones(12), np.ones(12)) for _ in range(100)]
    before = {p: p.read_bytes() for folder in [data, family, pca] for p in folder.iterdir()}
    result = score_cohort(data, [record], models, geometries)
    np.testing.assert_allclose(result['box_scores'], [.4, 1., 2., 3.], atol=1e-14)
    np.testing.assert_allclose(result['ellipsoid_scores'], [.5, 1., 2., 3.], atol=1e-14)
    assert all(p.read_bytes() == content for p, content in before.items())
    (data/'cal.mat').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='checksum'):
        score_cohort(data, [record], models, geometries)
