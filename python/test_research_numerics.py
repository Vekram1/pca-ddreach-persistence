import numpy as np
import pytest
from research_numerics import score_error_paths, error_supports, directional_model
from exact_relu_bounds import exact_relu_bounds


def test_whole_path_score_keeps_last_time_and_fixed_center():
    center=np.array([[1.,-1.],[1.,-1.]])
    errors=np.array([[[1.,-1.],[4.,3.]],[[1.,-1.],[1.,-1.]]])
    basis=np.broadcast_to(np.eye(2),(2,2,2));scales=np.ones((2,2))
    np.testing.assert_allclose(score_error_paths(errors,center,basis,scales,'box'),[4,0])
    np.testing.assert_allclose(score_error_paths(errors,center,basis,scales,'ellipsoid'),[5,0])
    with pytest.raises(ValueError):score_error_paths(errors,center,basis,scales*0,'box')


def test_rotated_support_preserves_correlation_and_calibrated_radius():
    basis=np.array([[[.6,-.8],[.8,.6]]]);scale=np.array([[2.,.5]])
    center=np.array([[1.,-2.]]);directions=np.eye(2);radius=3.
    lo,hi=error_supports(center,basis,scale,directions,radius,'box')
    np.testing.assert_allclose(hi[0]-center[0],[4.8,5.7])
    lo,hi=error_supports(center,basis,scale,directions,radius,'ellipsoid')
    np.testing.assert_allclose(hi[0]-center[0],3*np.sqrt([1.6,2.65]))
    np.testing.assert_allclose(lo+hi,2*center)


def test_directional_optimization_retains_output_dependencies():
    net=dict(W1=np.array([[1.],[-1.]]),b1=np.zeros(2),W2=np.array([[1.,-1.],[-1.,1.]]),b2=np.array([2.,3.]))
    directions=np.array([[1.,1.],[1.,-1.]])
    result=exact_relu_bounds(directional_model(net,directions),[-1.],[2.])
    np.testing.assert_allclose(result['lower'],[5.,-3.],atol=1e-6)
    np.testing.assert_allclose(result['upper'],[5.,3.],atol=1e-6)


def test_covariance_scaled_ellipsoid_matches_independent_mahalanobis_distance():
    from residual_geometry import fit_residual_geometry
    rng=np.random.default_rng(18);train=rng.normal(size=(200,3))@np.array([[3.,1.,0.],[0.,2.,1.],[0.,0.,.5]])
    test=rng.normal(size=(9,3));g=fit_residual_geometry(train)
    covariance=(train-g.mean).T@(train-g.mean)/len(train)
    expected=np.sqrt(np.einsum('ij,ji->i',test-g.mean,np.linalg.solve(covariance,(test-g.mean).T)))
    actual=score_error_paths(test[:,None],g.mean[None],g.basis[None],np.sqrt(g.eigenvalues)[None],'ellipsoid')
    np.testing.assert_allclose(actual,expected,rtol=1e-12)


def test_fresh_cohort_scores_and_directional_exclusion_use_real_mat_data(tmp_path):
    import json
    from scipy.io import loadmat
    from test_calibrate_hover import fixture
    from research_suite import score_cohort
    data,family,_=fixture(tmp_path)
    record=json.loads((data/'manifest.json').read_text())['chunks'][1]
    models=[loadmat(family/f'{q+1:03d}.mat') for q in range(100)]
    geometry=dict(center=np.full((100,12),.25),basis=np.broadcast_to(np.eye(12),(100,12,12)),scales=np.ones((100,12)),shape='ellipsoid')
    directional=dict(directions=np.eye(12),lower=np.zeros((101,12)),upper=np.zeros((101,12)))
    result=score_cohort(data,dict(count=4,role='evaluation',chunks=[record]),models,{'ellipsoid':geometry},directional)
    np.testing.assert_allclose(result['scores']['ellipsoid'],[.5,1.,2.,3.])
    assert result['projection_required_radius']['ellipsoid'].shape==(4,)
    np.testing.assert_array_equal(result['projection_required_radius']['ellipsoid'],result['directional_required_radius']['ellipsoid'])
    (data/'cal.mat').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='checksum'):score_cohort(data,dict(count=4,role='evaluation',chunks=[record]),models,{'ellipsoid':geometry},directional)
