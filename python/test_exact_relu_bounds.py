import numpy as np
import pytest
from exact_relu_bounds import exact_relu_bounds


def test_exact_bounds_preserve_relu_dependencies_and_negative_input_support():
    net = dict(W1=np.array([[1.], [-1.]]), b1=np.zeros(2), W2=np.array([[1., 1.], [1., -1.]]), b2=np.array([0., 3.]))
    result = exact_relu_bounds(net, [-1.], [2.])
    np.testing.assert_allclose(result['lower'], [0., 2.], atol=1e-6)
    np.testing.assert_allclose(result['upper'], [2., 5.], atol=1e-6)
    assert all(r['status'] == 0 for r in result['solves'])


def test_stable_neurons_and_fixed_input_dimensions_are_preserved():
    net = dict(W1=np.array([[1., 2.], [1., 0.], [1., 0.]]), b1=np.array([3., -4., 0.]),
               W2=np.array([[1., 7., 2.]]), b2=np.array([1.]))
    result = exact_relu_bounds(net, [-1., 0.], [2., 0.])
    np.testing.assert_allclose(result['lower'], [3.], atol=1e-6)
    np.testing.assert_allclose(result['upper'], [10.], atol=1e-6)
    with pytest.raises(ValueError):
        exact_relu_bounds(net, [2., 0.], [-1., 0.])
