# CSE7752 reconstructed Phase 1

The original historical Phase 1/2 source could not be recovered. This repository contains a new implementation with independent experimental results. The unchanged historical reports and their clearly labelled metrics remain in `history/`.

## Current verified state

- Stable tag: `rebuild-phase1-accepted` (`d875cea`). Original upstream baseline: `eb407052d00bbc8ca026a202933d7d8e7fbbb5d6`.
- All **91 tests passed**. The unchanged official harness, n=200/scenario, exited **0**. F1: S0 **0.967436**, S1 **0.953445**, S2 **0.954460**. FP/spectrum: **0.005 / 0.020 / 0.010**. Both NIST cohorts detected Ga in9/9 spectra.
- Numerical strict S2 targets are met; the actual command did not include `--strict`. Speed was125.6/139.8/138.4seconds per scenario, above the60-second soft target.
- Real median D/dof is306.901/114.259/303.318 for NIST1640a/NIST1643f/train. Median detections11/11/8. These large residuals and conditional-support uncertainty limit physical interpretation. No composition or concentration certification is claimed.
- Full details: `docs/rebuilt_phase1_evaluation.md`; exact logs/arrays under the separately preserved `outputs/rebuild_*` resources.
- Phase 2 development uses a **separate worktree and branch**, `cse7752-rebuild-phase2` / `rebuild/phase2`. This worktree retains the accepted Phase 1 default.

## Calibration qualification

The default profile is `configs/phase1_frozen_empirical.json`. It uses thresholds frozen from1,000 calibration spectra before5,000 independent validation spectra were inspected. All70 observed per-element FPRs are<=0.001; the worst is Mn4/4743=0.000843348. The additional preregistered pointwise one-sided95% Clopper–Pearson upper-bound criterion **failed for19/70** (maximum0.001928852). The original `failed_candidate.json` stays failed. Using the unchanged map as an explicitly empirical-only working profile is a disclosed release-policy choice made after that stricter failure, not a validated confidence certificate or a population-FPR guarantee.

`src/poisson_decomp_core.py` preserves the guarded numerical implementation byte for byte (SHA256`cc99c147157fed2dd1771c30290fb66922d2ce48991bc0c96e6c72c2d40f060c`). The thin entry binds the profile to core, forward-model, dictionary and scientific-configuration hashes. Explicit thresholds make no empirical-profile claim. The core's strict certificate loader still rejects a failed confidence candidate. A metadata flag inherited from the freeze into the old final failure record incorrectly says validation was unread; the independent review and working profile explicitly record that final validation was read, without rewriting the original record.

## Reproduce

Use `environment/requirements-rebuild-lock.txt`. The verified offline wheelhouse is separate and targets Linuxx86_64/CPython3.12, not macOS. `environment/README.md` describes offline installation; the OS and interpreter are not bundled.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu python -m pytest -q tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu python eval/acceptance_eval.py --repo . --n 200 --out outputs/my_new_reproduction
```

Choose a fresh output path. For complete provenance, wrap the command with `tools/run_recorded.py --out <new-record-directory> --input <source-file> -- <argv...>`. CLI: `python src/poisson_decomp.py --help`; required input is raw nonnegative counts, not a baseline-subtracted spectrum. Public coefficients are net counts retained inside the observed energy window; they are not concentrations.

The original6,000-sample continuous-fit run took3240.4seconds, peak individual-process RSS1,251,608KiB; corrected uncertainty validation used exact cached postprocessing after a frozen whole-AST equivalence proof. Coefficients, fitted means, deviance, nuisance and BIC were unchanged. The guard was independently regression-tested. This does not pretend the corrected solver performed6,000 fresh fits.

## Recover source and resources

The source checkpoint contains an incremental Git bundle above the pinned upstream baseline, all new/changed source/configuration/tests, exact run resources, task materials and SHA256 manifests. Original upstream data/source are located by the pinned Git commit rather than duplicated. Restoring requires that baseline. Every checkpoint has been restored into a fresh baseline-only clone, verifies protected data/B0/harness and proves the new commit was absent before bundle import. A restored default API call also passed; storage/startup checks are separate from scientific acceptance.

B0 and all104 original data files remain unchanged. The referee SHA256 remains`0c799eef99eb297c804b0d94dd56a1468a4637eb93a7b9a2c74f15119b5e62b3`. New outputs never replace historical data/results. No push or PR has been performed.
