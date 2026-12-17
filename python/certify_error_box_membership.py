"""Find an exact ReLU image plus oriented-error-box membership witness."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def error_box_witness(net, lower, upper, target, geometry, radius):
    w, b, v, c = [np.asarray(net[k], dtype=float) for k in ['W1', 'b1', 'W2', 'b2']]
    b, c = b.ravel(), c.ravel()
    lower, upper, target = map(np.asarray, [lower, upper, target])
    n, m = len(lower), len(b)
    lo = np.maximum(w, 0)@lower + np.minimum(w, 0)@upper + b
    hi = np.maximum(w, 0)@upper + np.minimum(w, 0)@lower + b
    matrix = np.vstack([
        np.hstack([w, -np.eye(m), np.zeros((m, m))]),
        np.hstack([-w, np.eye(m), -np.diag(lo)]),
        np.hstack([np.zeros((m, n)), np.eye(m), -np.diag(hi)]),
    ])
    bound = np.r_[-b, b-lo, np.zeros(m)]
    p = geometry.basis.T@v
    center = geometry.basis.T@(target-c-geometry.mean)
    support = radius*geometry.omega
    extra = np.hstack([np.zeros((len(target), n)), p, np.zeros((len(target), m))])
    matrix = np.vstack([matrix, extra, -extra])
    bound = np.r_[bound, center+support, support-center]
    zlo, zhi = (lo >= 0).astype(float), (hi > 0).astype(float)
    zlo[hi <= 0] = 0
    result = milp(np.zeros(n+2*m), integrality=np.r_[np.zeros(n+m), np.ones(m)],
        bounds=Bounds(np.r_[lower, np.maximum(lo, 0), zlo], np.r_[upper, np.maximum(hi, 0), zhi]),
        constraints=LinearConstraint(matrix, -np.inf, bound), options=dict(time_limit=60, mip_rel_gap=0))
    if result.status == 2:
        return dict(included=False, status='proven_infeasible_within_solver_tolerances')
    if result.status != 0:
        raise RuntimeError(f'Membership not resolved: {result.message}')
    x = result.x[:n]
    predicted = v@np.maximum(w@x+b, 0)+c
    principal = geometry.basis.T@(target-predicted-geometry.mean)
    violation = max(0., float(np.max(np.abs(principal)-support)))
    if violation > 1e-7 or np.any(x < lower-1e-8) or np.any(x > upper+1e-8):
        raise ValueError('Returned membership witness failed direct checking')
    return dict(included=True, status='feasible_witness', input=x.tolist(),
                max_physical_constraint_violation=violation, residual_principal=principal.tolist())
