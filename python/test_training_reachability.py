import numpy as np
import pytest

from plot_training_reachability import inflate_coordinate_bounds
from residual_geometry import ResidualGeometry, fit_residual_geometry


def test_inflation_adds_rotated_support_and_residual_mean():
    basis = np.array([[.6,-.8],[.8,.6]])
    latent = np.array([[-2.,-.5],[-2.,.5],[2.,-.5],[2.,.5]])
    geometry = fit_residual_geometry(latent@basis.T+[1.,-2.])
    lower,upper = inflate_coordinate_bounds([10.,-10.],[12.,-8.],geometry)
    np.testing.assert_allclose(lower,[9.4,-13.9],atol=1e-12)
    np.testing.assert_allclose(upper,[14.6,-8.1],atol=1e-12)
    lower,upper = inflate_coordinate_bounds([10.,-10.],[12.,-8.],geometry,radius=0)
    np.testing.assert_allclose(lower,[11.,-12.],atol=1e-12)
    np.testing.assert_allclose(upper,[13.,-10.],atol=1e-12)


def test_error_and_surrogate_variation_are_independent():
    geometry = ResidualGeometry(np.array([0.]),np.array([[-1.]]),np.array([1.]),np.array([1.]))
    lower,upper = inflate_coordinate_bounds([-1.],[1.],geometry)
    np.testing.assert_allclose(lower,[-2.])
    np.testing.assert_allclose(upper,[2.])
    with pytest.raises(ValueError):
        inflate_coordinate_bounds([2.],[1.],geometry)
    with pytest.raises(ValueError):
        inflate_coordinate_bounds([-1.],[1.],geometry,radius=-1)
