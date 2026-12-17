"""Globally optimize one-hidden-layer ReLU outputs over an input box."""
import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def exact_relu_bounds(net, lower, upper, time_limit=60):
    w, b, v, c = [np.asarray(net[k], dtype=float) for k in ['W1', 'b1', 'W2', 'b2']]
    b, c = b.ravel(), c.ravel()
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (lower.ndim != 1 or upper.shape != lower.shape or np.any(lower > upper)
            or w.shape != (len(b), len(lower)) or v.shape != (len(c), len(b))
            or any(not np.isfinite(a).all() for a in [w, b, v, c, lower, upper])):
        raise ValueError('Invalid network or input box')
    n, m = len(lower), len(b)
    pre_low = np.maximum(w, 0) @ lower + np.minimum(w, 0) @ upper + b
    pre_high = np.maximum(w, 0) @ upper + np.minimum(w, 0) @ lower + b
    identity = np.eye(m)
    # Variables are [input, post-ReLU activations, binary activation flags].
    # These three inequalities plus h>=0 encode each ReLU exactly.
    matrix = np.vstack([
        np.hstack([w, -identity, np.zeros((m, m))]),
        np.hstack([-w, identity, -np.diag(pre_low)]),
        np.hstack([np.zeros((m, n)), identity, -np.diag(pre_high)]),
    ])
    bound = np.r_[-b, b-pre_low, np.zeros(m)]
    variable_lower = np.r_[lower, np.maximum(pre_low, 0), (pre_low >= 0).astype(float)]
    variable_upper = np.r_[upper, np.maximum(pre_high, 0), (pre_high > 0).astype(float)]
    # A neuron identically zero may use either binary flag; choose inactive.
    variable_lower[n+m:][pre_high <= 0] = 0
    bounds = Bounds(variable_lower, variable_upper)
    constraints = LinearConstraint(matrix, -np.inf, bound)
    integrality = np.r_[np.zeros(n+m), np.ones(m)]
    lows, highs, records = [], [], []
    for j in range(len(c)):
        extrema = []
        scale = max(float(np.max(np.abs(v[j]))), np.finfo(float).tiny)
        for sign in [1., -1.]:
            objective = np.r_[np.zeros(n), sign*v[j]/scale, np.zeros(m)]
            started = time.perf_counter()
            result = milp(objective, integrality=integrality, bounds=bounds, constraints=constraints,
                          options=dict(time_limit=time_limit, mip_rel_gap=0.))
            if result.status != 0 or result.x is None:
                raise RuntimeError(f'Global coordinate optimization did not finish: {result.message}')
            dual = float(result.mip_dual_bound if result.mip_dual_bound is not None else result.fun)
            physical_dual = sign*dual*scale + c[j]
            witness = np.maximum(w @ result.x[:n] + b, 0) @ v[j] + c[j]
            primal = sign*float(result.fun)*scale + c[j]
            witness_error = abs(witness-primal)
            if witness_error > 1e-6*(1+abs(primal)):
                raise RuntimeError('MILP witness does not match direct network evaluation')
            # Use the global dual bound in the outward direction. Padding is
            # numerical, not an interval-arithmetic proof of the solver itself.
            padding = 1e-8*(1+abs(physical_dual))
            extrema.append(physical_dual-sign*padding)
            records.append(dict(coordinate=j+1, direction='lower' if sign == 1 else 'upper',
                status=int(result.status), primal=primal, dual=physical_dual,
                absolute_gap=float(abs(result.fun-dual)*scale), witness_error=float(witness_error),
                witness_input=result.x[:n].tolist(), nodes=int(result.mip_node_count or 0),
                runtime_seconds=time.perf_counter()-started))
        lows.append(extrema[0]); highs.append(extrema[1])
    return dict(lower=np.array(lows), upper=np.array(highs), solves=records)
