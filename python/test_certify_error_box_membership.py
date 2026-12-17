import numpy as np
from certify_error_box_membership import error_box_witness
from residual_geometry import ResidualGeometry


def test_membership_can_hold_when_original_prediction_error_exceeds_the_box():
    net = dict(W1=np.array([[1.], [-1.]]), b1=np.zeros(2), W2=np.array([[1., 1.]]), b2=np.zeros(1))
    g = ResidualGeometry(np.zeros(1), np.eye(1), np.ones(1), np.ones(1))
    # |x| ranges over [0,2]. A target 2.1 lies in the inflated set [−.2,2.2].
    witness = error_box_witness(net, [-1.], [2.], [2.1], g, .2)
    assert witness['included']
    assert abs(2.1-abs(witness['input'][0])) <= .2+1e-7
    assert not error_box_witness(net, [-1.], [2.], [3.], g, .2)['included']
