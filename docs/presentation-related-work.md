# Related work for the geometry comparison

The project studies how residual orientation, shape and scale affect statistical
reachability on a reconstructed quadcopter benchmark. Its contribution is a
controlled comparison and an explanation of geometric tradeoffs; conformal
ellipsoids, PCA and mixed-integer neural verification already have substantial
prior work. The eight paragraphs below give each paper's technique, its connection
to this project and the difference in scope. Bibliographic details and primary
links follow the narrative.

## Statistical reachability and residual geometry

Hashemi, Lindemann and Deshmukh's **PCA-DDReach** [1] partitions trajectory
prediction into smaller neural surrogates, fits a residual center and full PCA
basis for each segment, and calibrates a normalized maximum score to inflate the
surrogate flowpipe with oriented boxes. Our reconstructed 100-segment hovering
experiment follows that framework and retains its predictors and fitted PCA
geometry for the main comparison. We separately vary orientation, box versus
ellipsoid constraints and scale estimation, and evaluate coordinate widths,
residual volumes and fixed-direction verification bounds rather than assuming
that improvement in one metric implies improvement in all of them.
[Sections 3.1–3.2 and Appendix A.1](https://arxiv.org/html/2505.14935v1#S3).

The earlier **DDReach** method of Hashemi, Lindemann and Deshmukh [2] learns a
trajectory surrogate, performs neural reachability and uses robust conformal
inference on the largest weighted component error; its quantile-oriented training
and analytic scale update aim to reduce conservatism. Our work shares the
surrogate-plus-calibrated-error construction and uses a pinned author checkpoint
as contextual baseline. The controlled geometry comparison instead holds the
segmented 2025 surrogate family fixed, so a mean-centered original-axis box in
that ablation must not be described as a reproduction of the full 2024 method.
[Sections 3–4, especially Equation 4.3](https://arxiv.org/html/2407.11609v1#S4).

Tumu et al. [3] cluster predictor residuals and optimize convex shape templates
on one dataset, then use a separate dataset to conformalize the resulting score;
they also extend the construction to cover future time-series values. Like that
work, our comparison treats the score's geometry as a design choice and fits its
parameters before final calibration. We use a small fixed set of single-mode
box and ellipsoid constructions around the same quadcopter predictors, without
their clustering or volume-optimization procedure, and therefore do not claim
to introduce the general idea of conformal shape design.
[Introduction and Sections 3–4](https://proceedings.mlr.press/v242/tumu24a/tumu24a.pdf).

## Calibration and the meaning of coverage

Lei et al. [4] analyze full and split conformal regression, including normalized
residuals whose location and local spread are fitted on the proper training
split before calibrating on held-out samples. Our construction similarly freezes
the predictor and residual normalization before computing a quantile from an
independent calibration pool. Our response is a complete multivariate trajectory,
reduced to one maximum-over-time score, while their main presentation concerns
regression bands; input-dependent local scaling is established background rather
than a new contribution of our scale ablation.
[Section 5.2](https://arxiv.org/html/1604.04173v2#S5.SS2).

Barber et al. [5] distinguish marginal predictive coverage from coverage
conditional on the test input and prove limitations for unrestricted
distribution-free conditional guarantees and certain relaxations. Our reported
coverage likewise averages over the sampled initial-state and stochastic
trajectory distribution. Their work is a theoretical limits analysis, whereas
ours compares finite-sample constructions empirically; it explains why neither
a pooled success rate nor a narrow region establishes the target coverage at
every initial state.
[Sections 2–4](https://www.stat.berkeley.edu/~ryantibs/papers/limits.pdf).

## Reachability representations and verification

Bak and Duggirala [6] compute simulation-equivalent reachability for linear
systems with bounded piecewise-constant inputs using generalized stars,
Minkowski sums and linear programming, with decomposition and warm starts to
reduce verification cost. Our project uses the same underlying idea of retaining
relations among state components instead of replacing every set by independent
coordinate intervals. Their guarantee covers fixed-step simulations of known
linear dynamics, while our nonlinear stochastic benchmark uses a learned
surrogate plus statistical residual inflation; their deterministic guarantee
does not transfer to our original quadcopter dynamics.
[Sections 2–3](https://stanleybak.com/papers/bak2017cav.pdf).

Tran et al.'s **NNV** [7] implements exact and over-approximate neural reachability
with several set representations; its star algorithms handle affine maps and
activation functions while preserving useful dependencies. Our reproduction
uses NNV for the reconstructed 2024 baseline and compares geometric bounds on
the frozen 2025 neural surrogates. Our main support computations use direct
ReLU mixed-integer optimization after an exact-star enumeration pilot reached
an operational time limit, so we report a backend substitution rather than
claiming to have constructed the paper's complete exact-star unions.
[Section 3.2](https://assured-autonomy.isis.vanderbilt.edu/files/TranCAV2020.pdf).

Tjeng, Xiao and Tedrake [8] formulate properties of piecewise-linear neural
networks as mixed-integer programs, using tight nonlinear formulations and
presolve to improve verification performance. Our output-coordinate and coupled
directional bounds similarly encode ReLU activations and optimize a linear
network-output objective over the initial box, retaining dependence among
outputs. Their main application evaluates adversarial robustness of classifiers;
ours computes support bounds for trajectory surrogates and then adds separately
calibrated error supports, without implementing their full verifier or claiming
a new MILP formulation.
[Sections 3–4](https://groups.csail.mit.edu/robotics-center/public_papers/Tjeng17.pdf).

## References

1. Navid Hashemi, Lars Lindemann and Jyotirmoy V. Deshmukh. *PCA-DDReach:
   Efficient Statistical Reachability Analysis of Stochastic Dynamical Systems
   via Principal Component Analysis*. International Conference on Neuro-symbolic
   Systems, PMLR 288:693–707, 2025.
   [Publisher record](https://proceedings.mlr.press/v288/hashemi25a.html).
2. Navid Hashemi, Lars Lindemann and Jyotirmoy V. Deshmukh. *Statistical
   Reachability Analysis of Stochastic Cyber-Physical Systems under Distribution
   Shift*. arXiv:2407.11609, 2024.
   [Primary full text](https://arxiv.org/html/2407.11609v1).
3. Renukanandan Tumu, Matthew Cleaveland, Rahul Mangharam, George J. Pappas and
   Lars Lindemann. *Multi-modal Conformal Prediction Regions by Optimizing Convex
   Shape Templates*. Learning for Dynamics and Control, PMLR 242:1343–1356, 2024.
   [Publisher record](https://proceedings.mlr.press/v242/tumu24a.html).
   The linked proceedings PDF uses the expanded title *Multi-Modal Conformal
   Prediction Regions with Simple Structures by Optimizing Convex Shape
   Templates* and a different author ordering; use the publisher's citation
   export consistently in the submitted bibliography.
4. Jing Lei, Max G'Sell, Alessandro Rinaldo, Ryan J. Tibshirani and Larry
   Wasserman. *Distribution-Free Predictive Inference for Regression*. Journal
   of the American Statistical Association 113(523):1094–1111, 2018.
   [Author-hosted published article](https://www.stat.cmu.edu/~ryantibs/papers/conformal-jasa.pdf),
   [DOI](https://doi.org/10.1080/01621459.2017.1307116).
5. Rina Foygel Barber, Emmanuel J. Candès, Aaditya Ramdas and Ryan J. Tibshirani.
   *The Limits of Distribution-Free Conditional Predictive Inference*.
   Information and Inference 10(2):455–482, 2021.
   [Author-hosted published article](https://www.stat.berkeley.edu/~ryantibs/papers/limits.pdf),
   [DOI](https://doi.org/10.1093/imaiai/iaaa017).
6. Stanley Bak and Parasara Sridhar Duggirala. *Simulation-Equivalent Reachability
   of Large Linear Systems with Inputs*. Computer Aided Verification, 2017.
   [Author-hosted paper](https://stanleybak.com/papers/bak2017cav.pdf).
7. Hoang-Dung Tran et al. *NNV: The Neural Network Verification Tool for Deep
   Neural Networks and Learning-Enabled Cyber-Physical Systems*. Computer Aided
   Verification, 2020.
   [Author-group full text](https://assured-autonomy.isis.vanderbilt.edu/files/TranCAV2020.pdf),
   [DOI](https://doi.org/10.1007/978-3-030-53288-8_1).
8. Vincent Tjeng, Kai Xiao and Russ Tedrake. *Evaluating Robustness of Neural
   Networks with Mixed Integer Programming*. International Conference on
   Learning Representations, 2019.
   [Conference paper](https://openreview.net/pdf?id=HyGIdiRqtm),
   [Author-group copy](https://groups.csail.mit.edu/robotics-center/public_papers/Tjeng17.pdf).

## Presentation claims supported by these connections

A defensible framing is: **a reproduction and controlled empirical study of how
orientation, shape and scaling change statistical reachability conservatism**.
PCA-DDReach and DDReach establish the comparison framework; Tumu and Lei establish
that residual shape and normalization can be designed before calibration; Barber
sets limits on the coverage interpretation; Bak, NNV and Tjeng explain why
dependency-preserving set or optimization methods matter for verification.
Whether a particular candidate improves the benchmark belongs in the experiment
results, not in the prior-work claims. Smaller residual volume alone does not
establish smaller final-flowpipe volume, and marginal calibration does not imply
continuous-time safety or conditional coverage for every initial state.
