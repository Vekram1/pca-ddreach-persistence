"""Shared box calibration for explicitly modeled disturbance regimes."""

from dataclasses import replace

import numpy as np
from scipy.stats import binom

from calibration import calibrate_scores


def fit_regime_scales(projected_errors, original_scales, quantile, fit_weight):
    """Fit positive per-time, per-principal-direction relative scales."""
    original = np.asarray(original_scales, dtype=float)
    if original.ndim != 2 or not original.size or not np.all(np.isfinite(original) & (original > 0)):
        raise ValueError("The original scales must be finite and positive")
    if not 0 < quantile < 1 or not 0 <= fit_weight <= 1:
        raise ValueError("Expected an interior quantile and a fit weight in [0, 1]")

    estimates = []
    for samples in projected_errors:
        errors = np.asarray(samples, dtype=float)
        if errors.ndim != 3 or not len(errors) or errors.shape[1:] != original.shape or not np.isfinite(errors).all():
            raise ValueError("Expected finite projected errors with time and direction axes matching the scales")
        estimates.append(np.quantile(np.abs(errors), quantile, axis=0))
    if not estimates:
        raise ValueError("At least one regime of projected errors is required")

    # Keep the score defined even if a direction is identically zero in fitting.
    fitted = np.maximum(np.maximum.reduce(estimates), 0.01 * original)
    return np.exp((1 - fit_weight) * np.log(original) + fit_weight * np.log(fitted))


def calibrate_regimes(scores_by_regime, coverage, confidence=None):
    """Return a common radius and the constituent finite-sample calibrations."""
    if not scores_by_regime:
        raise ValueError("At least one modeled disturbance regime is required")
    calibrations = {
        name: calibrate_scores(scores, coverage)
        for name, scores in scores_by_regime.items()
    }
    if confidence is not None:
        if not 0 < confidence < 1:
            raise ValueError("Confidence must lie in (0, 1)")
        failure_per_regime = (1 - confidence) / len(calibrations)
        for name, calibration in calibrations.items():
            count = calibration.sample_count
            # The binomial upper tail bounds the chance that this order statistic
            # is below the population quantile. Allocate risk by a union bound.
            rank = max(calibration.rank, 1 + int(binom.isf(failure_per_regime, count, coverage)))
            if rank > count:
                raise ValueError(f"Requested confidence requires a rank beyond the scores in {name}")
            threshold = np.partition(np.asarray(scores_by_regime[name], dtype=float), rank-1)[rank-1]
            calibrations[name] = replace(calibration, rank=rank, threshold=float(threshold))
    return max(calibration.threshold for calibration in calibrations.values()), calibrations


def directional_radius_scores(values, lower, upper, center, half_width):
    """Score membership in a nested intersection of directional slabs."""
    values, lower, upper, center, half_width = (
        np.asarray(array, dtype=float) for array in (values, lower, upper, center, half_width)
    )
    if values.ndim != 3 or not values.size or not all(
        array.shape == values.shape[1:] for array in (lower, upper, center, half_width)
    ):
        raise ValueError("Expected path projections and matching time-by-direction bounds")
    if not all(np.isfinite(array).all() for array in (values, lower, upper, center, half_width)):
        raise ValueError("Directional scores require finite inputs")
    if np.any(lower > upper) or np.any(half_width <= 0):
        raise ValueError("Expected ordered directional bounds and positive half-widths")

    violation = np.maximum(lower + center - values, values - upper - center)
    return np.maximum(0., (violation / half_width).max(axis=(1, 2)))
