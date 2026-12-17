import numpy as np
import pytest
from evaluate_hover_experiment import coverage_summary


def test_zero_failure_bound_uses_trajectory_count_and_exact_binomial_formula():
    result = coverage_summary(np.ones(30000, dtype=bool))
    assert result['failures'] == 0 and result['trajectories'] == 30000
    assert result['coverage'] == 1.
    assert result['one_sided_95_failure_upper'] == pytest.approx(1-.05**(1/30000))
    assert result['one_sided_95_failure_upper'] < .0001


def test_counting_one_bad_trajectory_does_not_become_one_bad_coordinate():
    result = coverage_summary([True, True, False, True])
    assert result['failures'] == 1 and result['coverage'] == .75
    assert result['two_sided_95_coverage_interval'][0] < .75 < result['two_sided_95_coverage_interval'][1]
