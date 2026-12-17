import numpy as np
import pytest

from calibration import calibrate_scores
from residual_geometry import ResidualGeometry
from ellipsoid_geometry import (ellipsoid_scores, ellipsoid_trajectory_scores,
                                ellipsoid_projection_bounds, ellipsoid_log_volume)


def geometry():
    return ResidualGeometry(np.array([1., -2.]), np.array([[.6, -.8], [.8, .6]]),
                            np.ones(2), np.array([2., .5]))


def test_scores_use_combined_principal_errors_and_whole_trajectory_maximum():
    g = geometry()
    normalized = np.array([[[.3, .4], [0., .25]], [[0., 0.], [-.6, .8]],
                           [[1., 0.], [0., -2.]], [[0., 0.], [0., 3.]]])
    errors = (normalized*g.omega) @ g.basis.T + g.mean
    scores = ellipsoid_trajectory_scores(errors, [g, g])
    np.testing.assert_allclose(scores, [.5, 1., 2., 3.], atol=1e-14)
    assert calibrate_scores(scores, '.4').threshold == pytest.approx(2.)


def test_rotated_ellipse_support_matches_analytic_extremizing_points_and_volume():
    g = geometry()
    directions = np.array([[1., 0.], [0., 1.], [1., -2.]])
    radius = 1.7
    low, high = ellipsoid_projection_bounds(g, directions, radius)
    for row, a in enumerate(directions):
        transformed = g.omega*(g.basis.T @ a)
        z = radius*transformed/np.linalg.norm(transformed)
        point = g.mean + g.basis @ (g.omega*z)
        opposite = g.mean - g.basis @ (g.omega*z)
        assert a @ point == pytest.approx(high[row])
        assert a @ opposite == pytest.approx(low[row])
    assert np.exp(ellipsoid_log_volume(g, radius)) == pytest.approx(np.pi*radius**2)
    zero_low, zero_high = ellipsoid_projection_bounds(g, directions, 0.)
    np.testing.assert_array_equal(zero_low, directions @ g.mean)
    np.testing.assert_array_equal(zero_low, zero_high)


def test_degenerate_direction_does_not_silently_ignore_unseen_residuals():
    g = ResidualGeometry(np.zeros(2), np.eye(2), np.ones(2), np.array([1., 0.]))
    np.testing.assert_array_equal(ellipsoid_scores([[.5, 0.]], g), [.5])
    assert np.isinf(ellipsoid_scores([[0., .1]], g)[0])
    assert ellipsoid_log_volume(g, 1.) == -np.inf
    with pytest.raises(ValueError):
        ellipsoid_projection_bounds(g, [[1., 0.]], -1.)


def test_last_recorded_time_and_last_coordinate_both_contribute_to_the_norm():
    g = ResidualGeometry(np.zeros(12), np.eye(12), np.ones(12), np.ones(12))
    errors = np.zeros((1, 100, 12))
    errors[0, 0, 0] = 2.
    errors[0, 99, 10:] = [3., 4.]
    np.testing.assert_array_equal(ellipsoid_trajectory_scores(errors, [g]*100), [5.])


def test_calibration_compensates_uniform_scale_changes_without_changing_the_set():
    g = geometry()
    wider = ResidualGeometry(g.mean, g.basis, g.eigenvalues, 2*g.omega)
    errors = np.array([[.3, .4], [.6, .8], [1.2, 1.6], [1.8, 2.4]])*g.omega @ g.basis.T+g.mean
    radius = calibrate_scores(ellipsoid_scores(errors, g), '.4').threshold
    other = calibrate_scores(ellipsoid_scores(errors, wider), '.4').threshold
    assert other == pytest.approx(radius/2)
    for a, b in zip(ellipsoid_projection_bounds(g, np.eye(2), radius),
                    ellipsoid_projection_bounds(wider, np.eye(2), other)):
        np.testing.assert_allclose(a, b, atol=1e-14)
    assert ellipsoid_log_volume(g, radius) == pytest.approx(ellipsoid_log_volume(wider, other))
