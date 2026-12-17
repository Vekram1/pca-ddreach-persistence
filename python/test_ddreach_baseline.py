import numpy as np
from ddreach_baseline import interpolate_coarse, fit_lp_scales


def test_fine_interpolation_uses_initial_state_at_first_boundary():
    coarse = np.array([[[2., 4.], [6., 8.]], [[4., 6.], [8., 10.]]])
    initial = np.array([[0., 0.], [2., 2.]])
    expected = np.array([[[1., 2.], [2., 4.], [4., 6.], [6., 8.]],
                         [[3., 4.], [4., 6.], [6., 8.], [8., 10.]]])
    np.testing.assert_array_equal(interpolate_coarse(coarse, initial), expected)


def test_analytic_lp_scales_preserve_scores_and_handle_zero_residual():
    errors = np.array([[0., 0.], [2., .5], [1., 1.]])
    before = np.array([4., 2.])
    after = fit_lp_scales(errors, before)
    np.testing.assert_array_equal(after, [4., 2.])
    errors = np.array([[0., 0.], [2., .25], [1., .125]])
    after = fit_lp_scales(errors, before)
    np.testing.assert_array_equal(after, [4., .5])
    np.testing.assert_allclose((errors/before).max(1), (errors/after).max(1))
