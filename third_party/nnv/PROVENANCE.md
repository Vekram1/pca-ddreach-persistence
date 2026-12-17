# NNV reachability subset

Source: [VeriVITAL NNV](https://github.com/verivital/nnv), tag `cav2023`, revision `289a58ec3384784e96c6cf29898764681445021f` (NNV 2.0).

Retrieved November 2, 2026. The selected MATLAB files are unmodified upstream bytes. `manifest.json` records their paths, URLs, and SHA-256 digests. The upstream MIT license is retained in `LICENSE`.

This is a small feedforward ReLU/star subset, not a full NNV installation. It supports the project's smoke test through `Star`, `LayerS`, and `PosLin`. Only add this directory to the MATLAB path during that test; do not recursively add the unrelated DDReach controller utilities, which contain another `NN` class.

The original smoke test uses `relax-star-range` with relaxation factor 1 and `estimateRanges` for conservative coordinate bounds, avoiding LP calls. The follow-up `matlab/smoke_test_nnv_lp.m` uses the unmodified LP dispatcher with MATLAB Optimization Toolbox `linprog`: exact/approximate-star on an analytic example and approximate-star on three trained models. Both scripts restore the MATLAB path afterward; no global MATLAB preferences are changed.
