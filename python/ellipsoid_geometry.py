"""Full-dimensional ellipsoid scores and supports for frozen PCA geometry."""
from math import lgamma, log, pi

import numpy as np


def _validate_geometry(geometry):
    mean = np.asarray(geometry.mean, dtype=float)
    basis = np.asarray(geometry.basis, dtype=float)
    scales = np.asarray(geometry.omega, dtype=float)
    if (mean.ndim != 1 or not len(mean) or scales.shape != mean.shape
            or basis.shape != (len(mean), len(mean)) or np.any(scales < 0)
            or any(not np.isfinite(a).all() for a in [mean, basis, scales])
            or not np.allclose(basis.T @ basis, np.eye(len(mean)), atol=1e-12, rtol=0)):
        raise ValueError('Expected a finite full orthonormal PCA basis and nonnegative scales')
    return mean, basis, scales


def _validate_radius(radius):
    if not np.isfinite(radius) or radius < 0:
        raise ValueError('Radius must be finite and nonnegative')


def ellipsoid_scores(errors, geometry):
    mean, basis, scales = _validate_geometry(geometry)
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 2 or errors.shape[1] != len(mean) or not np.isfinite(errors).all():
        raise ValueError('Expected finite sample-by-coordinate errors matching the geometry')
    magnitude = np.abs((errors-mean) @ basis)
    normalized = np.divide(magnitude, scales, out=np.zeros_like(magnitude), where=scales > 0)
    normalized[(scales == 0)[None, :] & (magnitude > 0)] = np.inf
    return np.hypot.reduce(normalized, axis=1)


def ellipsoid_trajectory_scores(errors, geometries):
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 3 or not geometries or errors.shape[1] != len(geometries):
        raise ValueError('Expected sample-by-time-by-coordinate errors and one geometry per time')
    scores = np.zeros(len(errors))
    for q, geometry in enumerate(geometries):
        scores = np.maximum(scores, ellipsoid_scores(errors[:, q], geometry))
    return scores


def ellipsoid_projection_bounds(geometry, directions, radius):
    mean, basis, scales = _validate_geometry(geometry)
    _validate_radius(radius)
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    if directions.ndim != 2 or directions.shape[1] != len(mean) or not np.isfinite(directions).all():
        raise ValueError('Projection directions must be finite and match the geometry')
    center = directions @ mean
    half_width = radius*np.hypot.reduce((directions @ basis)*scales, axis=1)
    return center-half_width, center+half_width


def ellipsoid_log_volume(geometry, radius):
    mean, _, scales = _validate_geometry(geometry)
    _validate_radius(radius)
    if radius == 0 or np.any(scales == 0):
        return -np.inf
    dimension = len(mean)
    return dimension/2*log(pi)-lgamma(dimension/2+1)+dimension*log(radius)+float(np.log(scales).sum())
