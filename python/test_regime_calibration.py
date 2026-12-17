import numpy as np
import pytest
from scipy.stats import binom

from regime_calibration import calibrate_regimes, directional_radius_scores, fit_regime_scales


def test_shape_adapts_to_different_coordinates_and_times_without_using_group_size():
    first = np.array([[[8., -1.], [1., 2.]], [[10., -1.], [1., 2.]]])
    second = np.tile([[[1., 3.], [4., -1.]]], (12, 1, 1))
    fitted = fit_regime_scales([first, second], np.ones((2, 2)), .5, 1.)
    np.testing.assert_allclose(fitted, [[9., 3.], [4., 2.]])


def test_common_box_reaches_each_regimes_calibrated_quantile():
    easier = np.arange(1., 41.)
    tougher = np.arange(1., 61.) * 2
    threshold, estimates = calibrate_regimes({"easier": easier, "tougher": tougher}, .9)
    assert threshold == max(est.threshold for est in estimates.values())
    assert estimates["tougher"].threshold > estimates["easier"].threshold
    for name, scores in (("easier", easier), ("tougher", tougher)):
        assert np.count_nonzero(scores <= threshold) >= estimates[name].rank


def test_fit_weight_zero_reproduces_original_scales_and_zero_errors_stay_positive():
    fitting_errors = [np.zeros((3, 2, 2))]
    original = np.array([[.2, .3], [.4, .5]])
    np.testing.assert_allclose(fit_regime_scales(fitting_errors, original, .9, 0.), original)
    assert np.all(fit_regime_scales(fitting_errors, original, .9, 1.) > 0)


def test_reject_invalid_group_or_geometry():
    with pytest.raises(ValueError, match="regime"):
        calibrate_regimes({}, .95)
    with pytest.raises(ValueError, match="scales"):
        fit_regime_scales([np.ones((3, 1, 2))], np.array([[0., 1.]]), .95, 1.)
    with pytest.raises(ValueError, match="projected errors"):
        fit_regime_scales([np.ones((3, 2, 2))], np.ones((1, 2)), .95, 1.)


def test_directional_score_is_smallest_radius_containing_entire_observed_path():
    lo, hi = np.array([[0., 1.], [1., 2.]]), np.array([[1., 2.], [3., 3.]])
    center = np.array([[.5, -1.], [0., .5]])
    half_width = np.array([[1., 2.], [.5, 2.]])
    targets = np.array([[[1.5, 1.], [2., 3.]], [[1.6, 0.], [4., 3.]],
                        [[.5, 0.], [0., 2.5]]])
    scores = directional_radius_scores(targets, lo, hi, center, half_width)
    np.testing.assert_allclose(scores, [0., 2., 2.])
    for radius in (0., 1.99, 2., 3.):
        inside = ((targets >= lo+center-radius*half_width)
                  & (targets <= hi+center+radius*half_width)).all(axis=(1, 2))
        np.testing.assert_array_equal(scores <= radius, inside)


def test_confidence_calibration_spends_risk_across_regimes():
    scores = {"nominal": np.arange(1200.), "stress": np.arange(800.) * 2}
    common, estimates = calibrate_regimes(scores, .95, confidence=.95)
    assert common == max(e.threshold for e in estimates.values())
    for name, estimate in estimates.items():
        assert binom.sf(estimate.rank-1, len(scores[name]), .95) <= .025
        assert binom.sf(estimate.rank-2, len(scores[name]), .95) > .025
        assert estimate.threshold == scores[name][estimate.rank-1]
    with pytest.raises(ValueError, match="rank"):
        calibrate_regimes({"too small": np.arange(10.)}, .95, confidence=.95)
