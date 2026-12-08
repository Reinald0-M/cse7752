# Reconstructed CSE7752: completed Phase 1 and experimental Phase 2

This is a new reconstruction. The original historical Phase 1/2 commits `330da19` / `fcd8f61` could not be recovered. Historical reports remain unchanged in `history/`; their values are not attributed to the new source.

## Versions and outcome

| Version | Restore ref | Outcome |
|---|---|---|
| Stable reconstructed Phase 1 | `rebuild-phase1-accepted` (`d875cea`) | Original referee exited 0; S0/S1/S2 F1 0.967436 / 0.953445 / 0.954460. Retain as the starting point for further improvement. |
| Production Phase 2 candidate | `rebuild-phase2-null-validation-failed` (`5b199a7`) | Default inference stays closed: the empirical null-validation gate failed. |
| Experimental Phase 2 comparison (this branch) | `rebuild-phase2-evaluated-not-accepted` | Same frozen physical model and thresholds, explicitly failed-qualified wrapper. Original referee exited 1: S1 F1 0.874251 < 0.90. Not accepted. |
| Full-native Phase 2 reference | `rebuild-phase2-fullnative-uncalibrated` (`254b2f2`) | Retained uncropped development implementation, not calibrated or accepted. |

Phase 1 uses an explicitly empirical-only profile. All 70 observed elementwise validation FPRs were <=0.001 on 5,000 independent validation spectra, but its extra pointwise 95% Clopper–Pearson criterion failed for 19/70. The failed confidence candidate is retained and never converted into a passed certificate. The working-profile policy decision is documented in `docs/rebuilt_phase1_evaluation.md`.

Phase 2 used 1,000 calibration and 2,000 independent validation spectra. Zn had 2 false positives / 1,899 absent trials = 0.00105319 > 0.001; 67/68 elements met the empirical criterion. Thresholds, seeds and sample counts were not tuned after failure. A separately labelled post-failure evaluation used exactly that frozen threshold map. Its S0/S1/S2 F1 was 0.921332 / 0.874251 / 0.884921. Passing unit tests or modest real-data deviance reductions does not establish acceptance.

Final combined tests: **159 passed, 2 skipped** (161 collected), pytest 36.41 s; recorded wall time 37.66 s. The skipped Phase 1 entry-specific tests are retained in the Phase 2 tree; see the final closure audit for exact reasons. Real-data composition and concentration are not certified; both stages retain large systematic residuals. Coefficients represent net counts retained inside the observed energy window, not ppm.

## Source and result locations

- `outputs/agent-report.md`: full final report, metric tables, limitations, commands and per-file change list.
- `outputs/rebuild_phase2_official_01/`: experimental referee results and exact recorded command/source hashes.
- `outputs/rebuild_phase2_real_experimental_01/`: frozen-threshold-only reclassification of the complete 156-spectrum real run, with original continuous arrays and six NIST figures. No refit is claimed.
- `configs/evidence/phase2_failed_null_validation/`: exact freeze, validation-start, failure and run records.
- `src/poisson_decomp_calibration_entry.py`: exact original Phase 2 calibration entry.
- `tools/evaluate_real_calibration.py`: exact original real-data recorder, retained alongside the later metadata-compatible recorder.
- Final archive attachments retain all 3,000 Phase 2 calibration/validation inputs, fits and metadata; the original 156-spectrum real run; full-native and bounded development; residual and independent statistical/mathematical reviews; the task materials and report-generation resources.
- The separate accepted Phase 1 package retains its complete source, results, 6,000-spectrum calibration/validation resources, historical reports and restore verification.

## Restore and reproduce

Read `REBUILD_RESOURCE_INDEX.md` and the archive's `RESTORE.md` first. Check every member against `MANIFEST.json`. Archives contain an incremental Git bundle above upstream baseline `eb407052d00bbc8ca026a202933d7d8e7fbbb5d6`, plus all added/changed files and selected resources. Unchanged upstream source/data must be obtained from that pinned baseline; these are not fully offline copies of the upstream repository.

Restore into a **new** directory. Do not reset an existing research checkout or copy over an existing run. Source refs allow separate Phase 1 and Phase 2 directories:

```bash
git switch --detach rebuild-phase1-accepted
# or, in a separate restored directory:
git switch --detach rebuild-phase2-evaluated-not-accepted
```

Use `environment/requirements-rebuild-lock.txt`. The separate verified wheelhouse targets Linux x86_64 / CPython 3.12; the OS and interpreter are not bundled and these wheels are not macOS wheels. `environment/README.md` gives installation and platform details.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu python -m pytest -q tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu python eval/acceptance_eval.py --repo . --n 200 --out outputs/my_new_reproduction
```

The Phase 2 command is expected to reproduce the recorded failed acceptance outcome, subject to environment-dependent numerical differences. The final Phase 2 physical source hashes match the recorded run even though later commits add metadata tools and documentation. Wrap new runs with `tools/run_recorded.py` and choose a new output path. Some historical provenance records contain absolute paths from the originating workspace; retain them as evidence and pass restored paths explicitly for new runs.

All 104 original data files, B0 and the acceptance harness remain unchanged. Referee SHA256: `0c799eef99eb297c804b0d94dd56a1468a4637eb93a7b9a2c74f15119b5e62b3`. New data products use new filenames; no reference line strengths or concentration values were invented. No GitHub push or PR was performed.
