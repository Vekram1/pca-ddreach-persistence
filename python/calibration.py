"""Finite-sample calibration using PCA-DDReach Equation (4)."""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from operator import index

import numpy as np


@dataclass(frozen=True)
class CalibrationResult:
    sample_count: int
    rank: int  # one-based, as written in the paper
    threshold: float
    coverage: float
    shift: float


def paper_calibration_rank(sample_count, coverage, shift=0):
    """Return a feasible one-based rank; never clip an infeasible rank."""
    try:
        count = index(sample_count)
    except TypeError as error:
        raise ValueError('Calibration sample count must be a positive integer') from error
    if isinstance(sample_count, bool) or count < 1:
        raise ValueError('Calibration sample count must be a positive integer')
    try:
        delta, tau = Fraction(str(coverage)), Fraction(str(shift))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError('Coverage and shift must be finite numbers') from error
    if not 0 < delta < 1 or not 0 <= tau <= 1:
        raise ValueError('Require 0 < coverage < 1 and 0 <= shift <= 1')
    # Exact arithmetic for the supplied decimal values prevents a rounded
    # product just above an integer from adding an unintended sample rank.
    rank = ceil(Fraction((count + 1)**2, count) * (delta + tau))
    if rank > count:
        raise ValueError(f'Equation (4) requests rank {rank} from {count} calibration scores; '
                         'no finite sample threshold is available')
    return rank


def calibrate_scores(scores, coverage, shift=0):
    """Select the observed score at the paper's rank without interpolation."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError('Expected a nonempty vector of finite nonnegative trajectory scores')
    rank = paper_calibration_rank(len(scores), coverage, shift)
    threshold = float(np.partition(scores, rank - 1)[rank - 1])
    return CalibrationResult(len(scores), rank, threshold, float(coverage), float(shift))
