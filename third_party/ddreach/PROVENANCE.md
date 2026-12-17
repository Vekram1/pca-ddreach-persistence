# DDReach hovering artifacts

Source: https://github.com/Navidhashemicodes/DDReach

Pinned revision: `ad22edbfda50774355af2b46503791709478dce1`.

Files in `hover/` were retrieved without modifications on October 30, 2026. `Control.mat`, the controller text, reader, dynamics, and generator originate from `Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/Test_cases/Submission/noisy_Quadrotor-problem_submission_noshift/`. `NN.m` and `sigmoid.m` originate from `Conf_TNN_overall_ss_trajectory_TCPS_robust_TV/src/TNN/`.

See `manifest.json` for exact source URLs and Git blob identities. The upstream repository does not expose a LICENSE file at this revision. These artifacts retain their upstream ownership and are included for this research reproduction; no project-wide license is assigned to them here.

The original main script has machine-specific paths and requests 100,000 training samples. Do not run it as the pilot entry point. The project generator uses the recovered controller/dynamics with explicit pilot settings. It does not establish which simulator settings produced the PCA-DDReach figures.
