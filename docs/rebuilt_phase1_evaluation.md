# Reconstructed Phase 1 evaluation

This is newly reconstructed code, not the lost historical source. Historical records remain in the complete archives and earlier Git history.

The unchanged official harness exited 0 for n=200 per scenario, seed=2026. Model source was frozen before this run. All 91 tests passed.

| Scenario | B0 F1 | Rebuilt F1 | Rebuilt FP/spectrum | Seconds | Median D/dof |
|---|---:|---:|---:|---:|---:|
| S0 | 0.644105 | 0.967436 | 0.005 | 125.6 | 1.011186 |
| S1 | 0.601581 | 0.953445 | 0.020 | 139.8 | 1.015215 |
| S2 | 0.602119 | 0.954460 | 0.010 | 138.4 | 1.016060 |

S2 also meets the numerical strict targets, but the command was run without --strict. The 60-second/scenario soft speed target was not met.

| Real data | n | Median D/dof | Median detections | Ga detection |
|---|---:|---:|---:|---:|
| nist-1643f-restr.csv | 9 | 114.258963 | 11.0 | 100% |
| nist-1640a-restr.csv | 9 | 306.901011 | 11.0 | 100% |
| train_raw.csv | 138 | 303.317958 | 8.0 | not a concentration check |

The frozen detection profile is explicitly empirical-only. In 5,000 independent clean-null validation spectra, all observed per-element FPRs were <=0.001 (worst Mn:4/4743=0.000843348). The additional preregistered pointwise 95% Clopper-Pearson criterion failed for 19/70 elements (worst upper0.001928852). The original failed_candidate remains failed. Using the unchanged thresholds as a working profile is a disclosed release-policy choice after that failure, not a passed confidence certificate or a population-FPR guarantee.

Large real-data D/dof and incomplete optimizer convergence remain limitations. Ga is an internal-standard sanity check, not validation of all components or concentrations. Real detections remain provisional.

The full official run took 482.240 seconds. Exact argv, package versions, inputs, source hashes, thread settings and wait4 resource use are in outputs/rebuild_phase1_official_01/record/run_manifest.json. Numerical model was commit a3fdbe2; later docs/tests commit0533e80 did not alter its bytes.

Recovery: baseline eb407052d00bbc8ca026a202933d7d8e7fbbb5d6 plus incremental source bundle; dependency lock and separate Linux CPython3.12 wheelhouse. A fresh baseline-only restore and default API smoke passed; these storage/startup checks are distinct from the scientific evaluation.
