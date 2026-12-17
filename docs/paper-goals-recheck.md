# Paper goals and the conservatism question

Primary sources checked November 30, 2026. This note distinguishes published
method choices from our interpretation of their implications.

## Did the 2024 paper use conformal inference?

Yes. The abstract explicitly lists robust conformal inference as the third step,
after learning a deterministic surrogate and analyzing its reachable set.
Section 4 uses a single normalized trajectory score, obtains a robust conformal
quantile, and inflates the surrogate flowpipe. Lemma 1 and Theorem 4.1 state the
coverage construction. The 2025 paper therefore changes an existing conformal
reachability method; it does not introduce conformal inference to this pipeline.
[2024 paper, abstract and Section 4](https://arxiv.org/html/2407.11609v1#S4).

## What did PCA-DDReach change?

The introduction states two contributions: smaller independent predictors from
the initial state to trajectory segments, and PCA-based error inflation.
Section 3.1 links small predictors to easier training and tighter neural
reachability, while its footnote acknowledges that large initial domains can
still require approximate stars. Section 3.2 addresses the older error box's
fixed origin and state-axis alignment by recentering and rotating it. All PCA
directions remain. Equations 12–15 use a normalized maximum score, training
maximum scales, and independent calibration. The resulting region is a box in
PCA coordinates, hence an oriented box in state coordinates. Section 3.2 also
cites earlier conformal coordinate-design work, including Tumu et al.
[2025 paper, Sections 1 and 3](https://arxiv.org/html/2505.14935v1#S3).
The [conference-hosted paper](https://neus-2025.github.io/files/papers/paper_93.pdf)
confirms the two contributions on its second page.

## Is replacing that box with an ellipsoid an overlooked idea?

The evidence does not support saying the authors overlooked ellipsoids.
Tumu et al., which PCA-DDReach cites, already studies conformal convex shape
templates including ellipsoids and hyperrectangles, followed by separate
calibration. [Tumu et al. (2024), Figure 1 and Sections 3–4](https://proceedings.mlr.press/v242/tumu24a/tumu24a.pdf).

Our mathematical interpretation is narrower: PCA chooses variance directions;
it does not solve an optimization problem for every downstream verification
constraint. A rotated box can have small joint volume while its projections on
individual state axes remain wide. Ellipsoids also require their own calibrated
radii, so they need not improve every direction. These statements motivate a
controlled comparison of orientation, shape, and scale; they do not establish
a flaw in either paper's coverage argument.

The defensible question is: **After fixing the predictors and coverage target,
which error geometry gives useful certificates for the constraints we actually
want to verify?** The local evidence for that question is in
[the final experiment report](final-research-results.md). Its findings concern
the reconstructed hovering benchmark and selected synthetic residual cases;
they do not prove general novelty or universal superiority.
