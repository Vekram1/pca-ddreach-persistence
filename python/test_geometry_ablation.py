import numpy as np
import pytest

from geometry_ablation import fit_centered_axis_scales, four_residual_scores, score_development_cohort
from residual_geometry import ResidualGeometry


def test_original_axis_scales_use_the_same_fixed_residual_center():
    errors = np.array([[2., 0.], [4., 4.]])
    mean = np.array([1., 1.])
    original = errors.copy()
    np.testing.assert_array_equal(fit_centered_axis_scales(errors, mean), [3., 3.])
    np.testing.assert_array_equal(errors, original)
    with pytest.raises(ValueError):
        fit_centered_axis_scales([[np.nan, 0.]], mean)


def test_all_four_scores_use_their_coordinate_frame_and_corresponding_training_scales():
    mean = np.array([1., -2.])
    basis = np.array([[.6, -.8], [.8, .6]])
    pca = ResidualGeometry(mean, basis, np.ones(2), np.array([2., .5]))
    axes = ResidualGeometry(mean, np.eye(2), np.ones(2), np.array([1.6, 1.9]))
    error = (np.array([[2., .5], [4., 1.]]) @ basis.T)+mean
    scores = four_residual_scores(error, axes, pca)
    np.testing.assert_allclose(scores['axis_box'], [1., 2.], atol=1e-14)
    np.testing.assert_allclose(scores['axis_ellipsoid'], [np.sqrt(1.25), 2*np.sqrt(1.25)], atol=1e-14)
    np.testing.assert_allclose(scores['pca_box'], [1., 2.], atol=1e-14)
    np.testing.assert_allclose(scores['pca_ellipsoid'], [np.sqrt(2), 2*np.sqrt(2)], atol=1e-14)


def test_cohort_reader_keeps_one_maximum_per_trajectory_in_each_variant(tmp_path):
    import json
    from scipy.io import loadmat
    from test_calibrate_hover import fixture
    data,family,_=fixture(tmp_path)
    record=json.loads((data/'manifest.json').read_text())['chunks'][1]
    models=[loadmat(family/f'{q+1:03d}.mat') for q in range(100)]
    pca=[ResidualGeometry(np.full(12,.25),np.eye(12),np.ones(12),np.ones(12)) for _ in models]
    axes=[ResidualGeometry(g.mean,np.eye(12),np.ones(12),np.full(12,2.)) for g in pca]
    result=score_development_cohort(data,[record],models,axes,pca)
    np.testing.assert_array_equal(result['scores']['pca_box'],[.5,1.,2.,3.])
    np.testing.assert_array_equal(result['scores']['pca_ellipsoid'],[.5,1.,2.,3.])
    np.testing.assert_array_equal(result['scores']['axis_box'],[.25,.5,1.,1.5])
    np.testing.assert_array_equal(result['scores']['axis_ellipsoid'],[.25,.5,1.,1.5])
    (data/'cal.mat').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='checksum'):
        score_development_cohort(data,[record],models,axes,pca)
