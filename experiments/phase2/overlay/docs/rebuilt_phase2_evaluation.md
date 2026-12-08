# Phase 2 evaluation: not accepted

The 1,000-calibration / 2,000-independent-validation run froze thresholds before validation. Its empirical elementwise FPR gate failed: Zn 2/1899 = 0.00105318588730911 > 0.001. All 77 independent provenance/protocol checks passed; the failure is statistical, not hidden threshold drift. No further samples, threshold tuning or seed changes were used.

A separate experimental wrapper explicitly marks `accepted_model=false` and `post_failure_evaluation_decision=true`. It delegates to the unchanged physical core and exactly frozen threshold map. The production candidate remains fail-closed. This evaluation is not a confidence-certificate publication.

The unchanged referee (`--n 200`, seed 2026, no `--strict`) exited **1**. S0/S1/S2 F1: 0.9213323883770375 / 0.8742514970059879 / 0.8849206349206348; S1 missed the 0.90 requirement. FP/spectrum: 0.005 / 0.035 / 0.035. Both NIST cohorts detected Ga in 9/9. Soft runtime target was not met. Full metrics, arrays and source/configuration hashes are in `outputs/rebuild_phase2_official_01/`.

Threshold-only postprocessing of the complete original 156-spectrum real run retains continuous fits, coefficient SEs, fitted means, deviance and nuisances exactly. Median detections: 9/8/7 for NIST1640a/NIST1643f/train; median D/dof: 284.300900 / 107.189923 / 302.098924. These values are not evidence of certified chemical composition or concentration; large structured residuals remain.

The final combined suite recorded 159 passed and 2 skipped, in 36.41 s pytest / 37.66 s recorded wall time. Unit, storage and import checks do not overturn either failed scientific criterion. Keep the separately accepted Phase 1 tag as the stable research starting point. The uncropped Phase 2 reference, bounded-source proof, dictionary provenance and all failure evidence remain preserved for later analysis.
