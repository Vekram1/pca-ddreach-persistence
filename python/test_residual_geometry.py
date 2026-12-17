import itertools

import numpy as np
import pytest

from residual_geometry import (ResidualGeometry, fit_residual_geometry, transform_residuals,
    reconstruct_residuals, residual_scores, trajectory_scores, projection_bounds, projection_area)


def correlated_errors():
    basis = np.array([[.6,-.8],[.8,.6]])
    latent = np.array(list(itertools.product([-2.,2.],[-.5,.5])))
    return latent@basis.T+np.array([1.,-2.]),basis


def test_full_basis_pca_centers_and_uses_population_covariance_and_training_maxima():
    errors,basis = correlated_errors()
    geometry = fit_residual_geometry(errors)
    np.testing.assert_allclose(geometry.mean,[1.,-2.],atol=1e-14)
    np.testing.assert_allclose(geometry.eigenvalues,[4.,.25],atol=1e-14)
    np.testing.assert_allclose(np.abs(geometry.basis.T@basis),np.eye(2),atol=1e-14)
    np.testing.assert_allclose(geometry.omega,[2.,.5],atol=1e-14)
    principal = transform_residuals(errors,geometry)
    np.testing.assert_allclose(principal.T@principal/len(errors),np.diag([4.,.25]),atol=1e-14)
    np.testing.assert_allclose(reconstruct_residuals(principal,geometry),errors,atol=1e-14)
    np.testing.assert_allclose(residual_scores(errors,geometry),np.ones(4),atol=1e-14)


def test_box_support_and_projected_area_match_enumerated_corners():
    errors,_ = correlated_errors()
    geometry = fit_residual_geometry(errors)
    corners = reconstruct_residuals(np.array(list(itertools.product(*[[-w,w] for w in geometry.omega]))),geometry)
    directions = np.array([[1.,0.],[0.,1.],[1.,-2.]])
    low,high = projection_bounds(geometry,directions)
    np.testing.assert_allclose(low,(corners@directions.T).min(0),atol=1e-14)
    np.testing.assert_allclose(high,(corners@directions.T).max(0),atol=1e-14)
    assert projection_area(geometry,[0,1])==pytest.approx(4.)
    assert projection_area(geometry,[0,1],radius=2)==pytest.approx(16.)


def test_projected_area_keeps_generators_from_unplotted_dimensions():
    basis = np.array([[.48,-.8,.36],[.64,.6,.48],[-.6,0,.8]])
    geometry = ResidualGeometry(np.zeros(3),basis,np.array([4.,1.,.25]),np.array([2.,1.,.5]))
    # The third principal generator contributes area in the first two state
    # coordinates. Dropping it would give 6.4 rather than the correct 7.6.
    assert projection_area(geometry,[0,1])==pytest.approx(7.6)
    low,high = projection_bounds(geometry,np.eye(3)[:2])
    np.testing.assert_allclose(low,[-1.94,-2.12],atol=1e-14)
    np.testing.assert_allclose(high,[1.94,2.12],atol=1e-14)


def test_rank_deficiency_retains_zero_direction_and_flags_unseen_error():
    geometry = fit_residual_geometry(np.array([[-1.,2.],[0.,2.],[1.,2.]]))
    assert geometry.basis.shape==(2,2) and len(geometry.omega)==2
    np.testing.assert_allclose(residual_scores([[0.,2.],[.5,2.]],geometry),[0.,.5])
    assert np.isinf(residual_scores([[0.,2.01]],geometry)[0])


def test_whole_trajectory_score_takes_maximum_over_every_segment_and_coordinate():
    first = fit_residual_geometry([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
    second = fit_residual_geometry([[-2.,3.],[2.,3.],[-2.,5.],[2.,5.]])
    errors = np.array([[[.1,.2],[6.,4.]],[[2.,0.],[0.,4.]]])
    np.testing.assert_allclose(trajectory_scores(errors,[first,second]),[3.,2.])
    with pytest.raises(ValueError):
        fit_residual_geometry([[np.nan,1.],[0.,1.]])
