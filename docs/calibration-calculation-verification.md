# Calibration calculation verification

Verified November 3, 2026. This checks the calculation with synthetic scores and
known PCA examples. It does not fit a threshold to the reserved 20,000 calibration
trajectories. Those trajectories remain unused.

## Contract and source

The public interfaces in `python/calibration.py` are
`paper_calibration_rank(sample_count, coverage, shift=0)` and
`calibrate_scores(scores, coverage, shift=0)`. They perform pure calculations,
without loading data or modifying fitted models, geometry, or input scores.

Use [PCA-DDReach Equation (4)](https://arxiv.org/html/2505.14935v1#S2.SS3)
literally for the reproduction:

```
k = ceil((L + 1) * (1 + 1/L) * (delta + tau))
rho_star = sorted_scores[k - 1]  # paper rank is one-based
```

The formula also appears unchanged in the local published PDF,
`output/reference/pca-ddreach-published.pdf`, Section 2.3, printed page 4.
The ordinary split-conformal rank `ceil((L + 1) * delta)` is a different rule.
At zero shift, the paper's extra factor is conservative; it is retained explicitly.

Decimal settings are evaluated with exact rational arithmetic before taking the
ceiling. A floating-point setting uses its displayed decimal string. No empirical
quantile interpolation or rank clipping is allowed. If the requested rank exceeds
the sample count, the function raises an error rather than returning a finite
threshold for an unsupported target.

## Checks and results

| Check | Expected and observed behavior |
| --- | --- |
| Current experiment: L=20,000, delta=0.9999, tau=0 | Rank 20,000; select the maximum score |
| Reduced sample count: L=1,000, same target | Reject unavailable rank 1,002 |
| Shifted example: L=10,000, delta=0.95, tau=0.04 | Rank 9,902 |
| Distinguish ordinary conformal: L=9, delta=0.9, tau=0 | Paper requests rank 10 and rejects; ordinary conformal would use rank 9 |
| Exact boundary: L=9, delta=0.81, tau=0 | Rank 9; a setting of 0.8100000000000001 requests rank 10 and rejects |
| Scores [10, 0.2, 0.1, 0.3], delta=0.4 | Rank 3, threshold 0.3; no interpolation or input mutation |
| Duplicate scores and all-zero scores | Ties are preserved; a zero threshold is valid |
| Empty, nonfinite, negative, or non-vector scores | Reject instead of returning a finite threshold |
| Invalid probability settings or sample counts | Reject |

The synthetic full-size test uses 20,000 artificial scores and selects their
maximum. Its numeric threshold is unrelated to the real calibration threshold.

The score remains the maximum normalized PCA residual across the complete
trajectory, following [Equations (11)–(15)](https://arxiv.org/html/2505.14935v1#S3.SS2).
One test uses the actual hover dimensions, 100 times and 12 coordinates, and puts
the largest errors at the first/last times and first/last coordinates. No point is
omitted or treated as an independent calibration sample.

A second example connects known, shifted and rotated PCA geometries to scores
`[0.5, 1, 2, 3]`. Calibration at coverage 0.4 selects radius 2. Joint principal-box
membership agrees with `score <= 2`. Independent enumeration of every box corner
verifies physical projection supports. The residual mean stays fixed while the
principal half-widths are multiplied by the radius. Existing inflation tests check
that surrogate and error supports add independently.

For a small exact statistical check, tests enumerate all 120 assignments of five
scores to four calibration slots and one fresh slot. With distinct scores,
inclusion frequency equals `k/(L+1)`; duplicate scores do not reduce it when closed
bounds are used. A shifted-target arithmetic case is also checked. This verifies
rank behavior, not a new proof of robust conformal inference or an empirical
coverage result on the quadcopter.

## Interpretation and remaining work

Use closed bounds (`<=`) for membership, including ties and zero-radius cases.
The paper sometimes writes strict inequalities but its error-set predicates use
closed bounds. Do not claim strict coverage for arbitrary tied scores.

Conformal coverage is marginal over calibration data and a new exchangeable
trajectory, conditional on a separately frozen training fit. It is not a guarantee
for each initial state or for each fixed realized calibration dataset. At tau=0,
deployment must match the calibration trajectory distribution; a positive tau is
an assumed bound on residual-distribution total variation, not estimated here.
The trajectory includes the 100 recorded future times; continuous-time inclusion
between them has not been established. Physical coordinate bands are projections
and cannot alone verify membership in the rotated error set.

Next, bind the calibrator to the existing frozen model/geometry hashes and stream
the reserved trajectories without refitting. Save one score per trajectory and
the selected rank/threshold, then regenerate the inflated bounds. The threshold
may be above or below one; the calculation does not force expansion relative to
the descriptive training radius. Fresh evaluation data remains separate.

## Validation

Tests were added before implementing rank and threshold behavior; each failed on
the missing calculation, then passed after implementation. The boundary is the
pure calibration interface, with score/geometry integration through the existing
PCA functions. No existing frozen training or PCA source was changed.

```
MPLCONFIGDIR=/private/tmp/pca-ddreach-mpl .venv/bin/python -m pytest python -q
```

Result: **39 passed**, including 24 calibration test cases. Machine-readable
verification and artifact hashes are saved in
`output/calibration/calculation_verification/report.json`.
