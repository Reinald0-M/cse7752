# Phase 2 full-native implementation checkpoint

This checkpoint implements dictionary rebuilding, native-grid response, per-series coefficients with full covariance aggregation, YAML dataset controls, additive inks export and residual diagnostics. It is **not** an accepted or calibrated Phase 2 model. The accepted Phase 1 tag/worktree remains independent.

All131 tests passed in38.65seconds. The original104 data files, B0 and referee remain unchanged. The6 default inks outputs match the original script byte for byte when both run in the same test environment. New products use distinct filenames and refuse overwrite.

The v2 dictionary contains89 series/68 elements on4096 native channels; Rh_L/Ru_L are excluded for documented reference contamination, not presumed sample absence. Negative bins are clipped only in reference-shape preparation and recorded. Original observation counts are never clipped. Ag_L's2.5eV grid phase is conservatively aligned with provenance. No series-ratio prior or invented line strengths are used. The actual fitted grid drops atoms below5% zero-response visible area.

A two-row, self-constructed timing fixture (seed61890311, not statistical validation) onCPU0–3 measured15.57seconds for the first row including JIT and9.97seconds warm, with full4096→1596 mapping and88 fitted atoms. Both nonlinear fits reached the400-iteration cap. Source, fixture, coefficients, nuisance and timings are saved underoutputs/forward_native_cost_01. This exposes a real cost/convergence concern before any Phase 2 holdout or official scenarios are used.

The main entry intentionally rejects default inference while Phase 2 has no published profile. Explicit development thresholds work; the standalone Phase 1 entry remains usable with its own frozen profile. Any subsequent bounded source-window acceleration must retain the full implementation and justify the approximation before calibration; it cannot be called exact.
