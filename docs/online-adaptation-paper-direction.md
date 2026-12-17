# Online adaptation: where the next experiment is justified

Research note, December 10, 2026. No new experiments were run for this note.

## Recommendation

For a course paper, the strongest next empirical question is whether **identifying a changed control response improves safe task completion**, with conventional adaptive control included as a baseline. Do not keep inventing exogenous torque waveforms until the adaptive AR predictor wins. The current results already show that predicting the recent disturbance sequence is not enough to beat well-smoothed compensation.

For a paper claiming a genuinely new method, neither an adaptive yaw controller nor online calibration plus a safety filter is a defensible novelty claim by itself. The established literature below already covers these components, including adaptive quadcopter control with online conformal uncertainty. A course-paper empirical study can still be useful if it precisely distinguishes tube-coverage failures, actual safety violations, and loss of useful task completion. Publication-level method novelty remains unestablished.

## When learning could help

There are two different sources of useful predictability.

1. **Context or action explains the disturbance.** If aerodynamic force depends on velocity, orientation, or the requested maneuver, then the current estimated force need not be the force encountered after the next action. A learned map from state/action to force can make a useful prediction. Neural-Fly provides physical evidence for this idea: it adapts coefficients of a learned aerodynamic representation and evaluates challenging wind conditions in real flights. Its comparison with a constant-basis adaptive variant is particularly relevant: the useful ingredient is a suitable representation of the dynamics, not merely the word “online.” This is an established approach, not an open novelty claim. [Neural-Fly, Science Robotics 2022](https://arxiv.org/html/2205.06908v2).

2. **The response to the control command changes.** A degraded actuator, different inertia, or changed actuator delay changes what the next command will do. In the scalar yaw model, an unknown effectiveness factor can be written as `r_dot = eta * torque / I + d`. A fixed-model observer can absorb the discrepancy into a lumped disturbance at the current command. Identifying `eta` can predict how that discrepancy changes when the command changes sign or magnitude. This is a mechanism-based reason to expect adaptation to help; it is not a guarantee that it will beat a strong observer or robust controller.

Adaptive INDI already estimates control effectiveness online and addresses measurement and actuator delays, with real-world experiments. It therefore supplies both physical motivation and an essential comparator. [Smeur, Chu, and de Croon, Journal of Guidance, Control, and Dynamics 39(3), 2016, DOI 10.2514/1.G001490](https://repository.tudelft.nl/record/uuid%3A31536cfa-89e1-4d44-873e-f2f398bd69ca).

Learning a periodic disturbance can also help if its phase or observable precursor is available soon enough. Demonstrating a win on one sinusoid would establish little generality. A random onset with no measurable precursor cannot be reliably predicted before it leaves evidence in the measurements.

## A realistic, bounded follow-up in this simulator

The existing yaw extension uses independent torque authority, a fixed moment of inertia, and first-order actuator lag. A small extension could introduce a hidden, bounded change in torque effectiveness and lag while retaining the same full-state aircraft model and noisy observations. Use repeated commanded turns so the controller encounters several command magnitudes and reversals. A single short hover or one turn may not provide enough excitation to distinguish changed effectiveness from an additive bias.

Keep external torque below 70% of the **true reduced** available countertorque, not 70% of the nominal actuator limit. Check task feasibility after any reduction in authority. Do not deliberately include physically unrecoverable cases in the main comparison.

Compare smoothed disturbance compensation plus the same safety filter; integral feedback with anti-windup; a frozen predictor using the same action/history information; online parameter identification; and a conventional adaptive/INDI-style baseline. If prediction-based planning is added, give a frozen-model planner the same horizon, objective, and optimization budget. Otherwise an apparent learning gain may come from preview control or a different controller architecture.

Estimate parameters from available inputs and noisy states using causally available integrated transitions. Do not give the learner true disturbance values or exact simulated accelerations unless every non-oracle baseline receives the same information. Log identification error as a diagnostic, but judge the controller on safe task completion, violation rate, intervention time, and task time.

## What would generalize

An interpretable gain/lag identification experiment supports generalization only across the tested uncertainty class. Hold out aircraft parameter combinations, change times, changes in both directions, maneuver speeds, and sensor-noise realizations. Include both gradual drift and abrupt bounded changes. Testing only a new random seed of one repeated waveform is insufficient.

Parameter identification itself needs excitation. Robust adaptive MPC already studies the tradeoff between good tracking and informative control, together with parameter sets, tube constraints, recursive feasibility, and stability. It is an established baseline family if the scope expands beyond the scalar yaw case. [Lu, Cannon, and Koksal-Rivet, International Journal of Robust and Nonlinear Control 31, 2021, DOI 10.1002/rnc.5175](https://arxiv.org/abs/1911.00865).

The current independent-yaw extension does not model a rotor mixer or competition between yaw, thrust, roll, and pitch authority. Consequently, it can test the mechanism but cannot establish general aircraft fault tolerance or hardware transfer. A hardware claim would require measured actuation parameters and closed-loop flight validation.

## Novelty boundary for a reachability-based paper

Conformal uncertainty regions, dynamic constraint tightening, and predictive reference generation for model-based control already appear together in Chee et al. Their work is a direct reason not to claim “use calibrated sets to change the reference safely” as a new method. [Chee, Silva, Hsieh, and Pappas, L4DC 2024](https://proceedings.mlr.press/v242/chee24a.html).

Closer still, SI-OCP quantifies combined disturbance and learning error without requiring state-derivative measurements and demonstrates adaptive quadcopter simulation with robust tube MPC. Its stated guarantees concern **long-run coverage and long-run safety**. These are not automatically a 95% whole-flight containment or safety certificate. The arXiv record was submitted April 7, 2026, revised October 9, 2026, and states acceptance to CDC 2026. [Cherenson and Panagou, SI-OCP](https://arxiv.org/abs/2604.06058).

A narrowly motivated question to investigate is whether a whole-trajectory statistical reachability construction can be used to certify **the ability of a corrective controller to recover and complete a finite-horizon task while its model is being updated**. The certificate must account for closed-loop data collection and policy changes; simply recalibrating old residuals is not enough. This is a candidate problem formulation, not an established literature gap or a proposed theorem.

Before pursuing that question as a new-method paper, specify exactly what probability statement will be proved, over which trajectories or times, under which disturbance/model assumptions, and how it differs from adaptive tube MPC and SI-OCP. If that distinction cannot be made precise, the honest paper scope is an empirical reproduction and stress-test study with strong baselines and explicit negative results.
