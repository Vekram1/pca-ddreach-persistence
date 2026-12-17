import itertools
from fractions import Fraction

import numpy as np
import pytest

from calibration import calibrate_scores, paper_calibration_rank
from residual_geometry import ResidualGeometry, trajectory_scores, projection_bounds


def test_paper_rank_uses_its_extra_correction_and_rejects_unattainable_targets():
    assert paper_calibration_rank(20000, '0.9999') == 20000
    assert paper_calibration_rank(10000, '0.95', '0.04') == 9902
    # Ordinary split conformal would choose rank 9 here. Equation (4)
    # instead requests rank 10, which cannot be selected from 9 scores.
    with pytest.raises(ValueError, match='rank 10.*9'):
        paper_calibration_rank(9, '.9')
    with pytest.raises(ValueError, match='rank 1002.*1000'):
        paper_calibration_rank(1000, '.9999')


def test_threshold_is_an_observed_order_statistic_without_interpolation_or_mutation():
    scores = np.array([10., .2, .1, .3])
    original = scores.copy()
    result = calibrate_scores(scores, '.4')
    # ceil((4+1)^2/4 * .4) = 3; use zero-based array index 2.
    assert result.rank == 3 and result.sample_count == 4
    assert result.threshold == .3
    np.testing.assert_array_equal(scores, original)
    assert calibrate_scores(scores[::-1], '.4').threshold == .3
    synthetic_scores = np.arange(20000, dtype=float)[::-1] / 10000
    full_size = calibrate_scores(synthetic_scores, '.9999')
    assert full_size.rank == 20000 and full_size.threshold == 1.9999


def test_decimal_rank_boundary_and_shift_are_not_lost_to_rounding():
    # (9+1)^2/9 * .81 = 9 exactly. One decimal step above it is infeasible.
    assert paper_calibration_rank(9, .81) == 9
    with pytest.raises(ValueError, match='rank 10'):
        paper_calibration_rank(9, '0.8100000000000001')
    ranks = [paper_calibration_rank(100, '.5', shift) for shift in ['0', '.01', '.1']]
    assert ranks == [52, 53, 62]


@pytest.mark.parametrize('count', [0, -1, 2.5, True])
def test_invalid_sample_counts_are_rejected(count):
    with pytest.raises(ValueError, match='positive integer'):
        paper_calibration_rank(count, '.5')


@pytest.mark.parametrize('coverage,shift', [
    (0, 0), (1, 0), (-.1, 0), ('.5', -.01), ('.5', 1.1),
    (np.nan, 0), ('.5', np.inf), ('invalid', 0),
])
def test_invalid_probability_inputs_are_rejected(coverage, shift):
    with pytest.raises(ValueError):
        paper_calibration_rank(100, coverage, shift)


@pytest.mark.parametrize('scores', [[], [[1., 2.]], [-1., 0.], [np.nan], [np.inf]])
def test_invalid_or_unbounded_scores_cannot_produce_a_finite_threshold(scores):
    with pytest.raises(ValueError, match='finite nonnegative'):
        calibrate_scores(scores, '.4')


def test_ties_use_closed_bounds_and_zero_scores_remain_zero():
    result = calibrate_scores([0., 1., 1., 9.], '.4')
    assert result.threshold == 1.
    assert np.count_nonzero(np.array([0., 1., 1., 9.]) <= result.threshold) == 3
    assert calibrate_scores(np.zeros(4), '.4').threshold == 0.


def test_finite_sample_coverage_by_exhaustive_exchangeable_rank_enumeration():
    # Enumerate all assignments to four calibration slots and one fresh slot.
    # This is a small exact rank check, not a Monte Carlo coverage estimate.
    for population, shift in [(range(5), '0'), (range(5), '.1'), ([0, 1, 1, 2, 2], '0')]:
        assignments = list(itertools.permutations(population))
        covered = 0
        for assignment in assignments:
            result = calibrate_scores(assignment[:4], '.4', shift)
            covered += assignment[4] <= result.threshold
        coverage = Fraction(covered, len(assignments))
        assert coverage - Fraction(shift) >= Fraction('.4')
        if len(set(population)) == 5:
            assert coverage == Fraction(result.rank, 5)


def test_calibration_connects_whole_trajectory_scores_to_frozen_pca_box_supports():
    basis = np.array([[0., -1.], [1., 0.]])
    geometries = [
        ResidualGeometry(np.array([1., -2.]), basis, np.ones(2), np.array([2., 4.])),
        ResidualGeometry(np.array([-3., 5.]), basis, np.ones(2), np.array([4., 2.])),
    ]
    # Each sample's worst normalized error occurs at a different time/axis.
    normalized = np.array([
        [[.5, 0.], [0., .25]], [[0., 1.], [.25, 0.]],
        [[.25, 0.], [0., -2.]], [[-3., 0.], [0., .5]],
    ])
    errors = np.stack([
        (normalized[:, q, :] * g.omega) @ g.basis.T + g.mean
        for q, g in enumerate(geometries)
    ], axis=1)
    scores = trajectory_scores(errors, geometries)
    np.testing.assert_array_equal(scores, [.5, 1., 2., 3.])
    result = calibrate_scores(scores, '.4')
    assert result.threshold == 2.
    np.testing.assert_array_equal(scores <= result.threshold, [True, True, True, False])
    for q, g in enumerate(geometries):
        principal = (errors[:, q, :] - g.mean) @ g.basis
        membership = (np.abs(principal) <= result.threshold * g.omega).all(axis=1)
        if q == 0:
            joint_membership = membership
        else:
            joint_membership &= membership
        # Independently enumerate oriented-box corners to verify projection
        # supports at the calibrated radius. The mean must not be scaled.
        corners = np.array(list(itertools.product([-2., 2.], repeat=2)))
        physical = (corners * g.omega) @ g.basis.T + g.mean
        low, high = projection_bounds(g, np.eye(2), result.threshold)
        np.testing.assert_array_equal(low, physical.min(axis=0))
        np.testing.assert_array_equal(high, physical.max(axis=0))
        np.testing.assert_array_equal((low + high) / 2, g.mean)
    np.testing.assert_array_equal(joint_membership, scores <= result.threshold)


def test_full_hover_score_includes_the_last_of_100_times_and_all_12_coordinates():
    geometry = ResidualGeometry(np.zeros(12), np.eye(12), np.ones(12), np.ones(12))
    errors = np.zeros((4, 100, 12))
    errors[0, 0, 0] = .5
    errors[1, 99, 0] = -1.
    errors[2, 0, 11] = 2.
    errors[3, 99, 11] = -3.
    scores = trajectory_scores(errors, [geometry] * 100)
    np.testing.assert_array_equal(scores, [.5, 1., 2., 3.])
    assert calibrate_scores(scores, '.4').threshold == 2.
