# Results: Original B0 vs Rebuilt P1

These tables summarize the currently preserved results for the original B0 and the rebuilt P1. Historical P1 numbers and P2 experiments are excluded. No experiments were rerun and no missing reference values were filled in.

## Recommended presentation order

1. **Table 1: Synthetic element-detection performance** — the main comparison with known elemental ground truth.
2. **Table 2: Recall by elemental contribution level** — whether the method recovers weak components.
3. **Table 3: Real-spectrum diagnostics for P1** — current behavior and remaining limitations on measured data.
4. Show the existing normalized decomposition figures, accompanied by **Supplementary Table A** if space permits.
5. Keep **Supplementary Table B** available to explain detection-threshold validation and its limits.

The main scientific objective is elemental decomposition. Reconstruction metrics are supporting consistency checks, rather than substitutes for composition ground truth.

## Table 1. Element-detection performance on the fixed synthetic benchmark

| Scenario | Model | Precision (%) | Recall (%) | F1 (%) | False positives per spectrum |
|---|---|---:|---:|---:|---:|
| S0: Clean | Original B0 | 55.04 | 77.63 | 64.41 | 2.410 |
| S0: Clean | Rebuilt P1 | 99.86 | 93.82 | 96.74 | 0.005 |
| S1: Fixed response mismatch | Original B0 | 49.31 | 77.12 | 60.16 | 3.325 |
| S1: Fixed response mismatch | Rebuilt P1 | 99.48 | 91.54 | 95.34 | 0.020 |
| S2: Random response mismatch | Original B0 | 50.40 | 74.76 | 60.21 | 3.075 |
| S2: Random response mismatch | Rebuilt P1 | 99.74 | 91.51 | 95.45 | 0.010 |

**Caption.** Comparison using the unchanged evaluation harness, with 200 spectra per scenario and seed 2026. S0 uses the original reference dictionary without added response mismatch. S1 applies a +15 eV energy offset, 25 eV additional Gaussian sigma at 6.4 keV, and 1% Si escape. S2 applies randomized response perturbations. Si is excluded from the element-detection score by the evaluation protocol. False positives per spectrum count incorrectly reported elements; they are not the fraction of spectra containing an error.

**Takeaway.** On this fixed synthetic benchmark, P1 achieves higher precision, recall, and F1, while reducing false positive element reports across all three scenarios.

**Scope.** This is a complete-pipeline comparison, without component ablations. The synthetic generator uses the reference dictionary, and S0 has an inverse-crime limitation. These results do not establish performance on unseen chemical systems or real composition labels. No repeated-seed uncertainty estimates are available in the preserved summary.

## Table 2. Element recall by ground-truth spectral contribution

| Scenario | Model | Trace: <2% (%) | Minor: 2–10% (%) | Major: >10% (%) |
|---|---|---:|---:|---:|
| S0: Clean | Original B0 | 7.04 | 57.34 | 97.66 |
| S0: Clean | Rebuilt P1 | 59.15 | 92.66 | 99.58 |
| S1: Fixed response mismatch | Original B0 | 8.14 | 57.87 | 98.80 |
| S1: Fixed response mismatch | Rebuilt P1 | 56.98 | 87.80 | 99.40 |
| S2: Random response mismatch | Original B0 | 6.52 | 53.47 | 97.80 |
| S2: Random response mismatch | Rebuilt P1 | 54.35 | 89.39 | 99.40 |

**Caption.** Recall stratified by the ground-truth elemental contribution level, using the same synthetic benchmark as Table 1. Contribution levels refer to spectral count contributions, not mass fractions or concentrations in ppm. The percentage ranges in the column labels define the contribution groups; the cell values are recall percentages.

**Takeaway.** The improvement is most apparent for trace and minor components. Trace-component recall remains approximately 54–59%, so weak-component recovery is still incomplete.

## Table 3. P1 diagnostics on the complete measured-spectrum cohorts

| Dataset | Spectra (n) | Median Poisson deviance / dof | Median detected elements | Ga detections | Optimizer success |
|---|---:|---:|---:|---:|---:|
| NIST 1640a | 9 | 306.901 | 11 | 9/9 | 9/9 |
| NIST 1643f | 9 | 114.259 | 11 | 9/9 | 8/9 |
| TXRF training set | 138 | 303.318 | 8 | N/A | 124/138 |

**Caption.** Cohort summaries for the rebuilt P1 with its frozen empirical detection thresholds. Ga is the internal-standard check for the two NIST cohorts; that check was not used as an acceptance criterion for the TXRF training set. The optimizer-success column reports the solver status, not proof of a global optimum.

**Interpretation.** P1 detects the Ga internal standard in every evaluated NIST spectrum. However, median deviance/dof remains much larger than the synthetic value of approximately 1, indicating substantial residual mismatch under the working count model. Element reports are provisional.

**Comparison boundary.** This is a P1 diagnostic table, not evidence that P1 improves real-data composition accuracy over B0. Complete verified composition labels are unavailable, and the preserved summaries do not provide a matched B0/P1 reconstruction comparison on a common scale. Real-data precision, recall, F1, and concentration accuracy must therefore not be inferred from this table.

## Supplementary Table A. Reconstruction errors for the three displayed real-spectrum examples

| Dataset | Example selection | Peak-normalized RMSE | Raw-count RMSE |
|---|---|---:|---:|
| NIST 1640a | Original row 0 | 0.007211 | 2572.15 |
| NIST 1643f | Original row 0 | 0.008622 | 1555.46 |
| TXRF training set | Original row 0 | 0.007578 | 2090.97 |

**Caption.** P1 reconstruction errors for the previously fixed examples shown in the normalized decomposition figures. These are individual examples, not cohort averages or medians. Examples were not selected by reconstruction error.

For each spectrum, s = max(observed). Observed counts, total reconstruction, elemental components, and background are all divided by the same s. The peak-normalized RMSE is sqrt(mean(((observed - fitted) / s)^2)), evaluated over the full observed energy window. It is a peak-scaled reconstruction discrepancy, not concentration error or elemental classification accuracy.

Small peak-normalized RMSE and large count-level deviance can occur together: peak scaling and high dynamic range can make structured residuals appear small. Both diagnostics should be retained.

## Supplementary Table B. Independent empirical validation of P1 detection thresholds

| Validation item | P1 result |
|---|---|
| Calibration spectra | 1,000 |
| Independent validation spectra | 5,000 |
| Threshold timing | Elementwise thresholds frozen before validation-score inspection |
| Empirical per-element FPR target | ≤0.001 |
| Elements meeting the empirical target | 70/70 |
| Largest observed per-element FPR | Mn: 4/4,743 = 0.00084335 |
| Additional one-sided 95% upper-bound criterion | Not met for 19/70 elements |
| Largest one-sided 95% upper bound | 0.001928852 |
| Interpretation | Empirical working configuration; no population-level FPR guarantee |

**Caption.** Per-element false positive rates are measured over validation mixtures in which that element is absent; the denominator is not restricted to blank spectra. This metric differs from the false positives per spectrum in Table 1. The additional 95% bound criterion was not met for all elements, so passing the empirical target must not be presented as a population-level or real-data guarantee.

## Suggested slide text

“P1 improves elemental detection on the fixed synthetic benchmark, particularly for weak contributions, while sharply reducing false positive reports. On measured spectra, decomposition remains preliminary: the Ga internal-standard check passes, but substantial residual mismatch persists and complete composition ground truth is unavailable.”

## Results not suitable as headline tables yet

- **Real-data element precision, recall, or F1:** complete reliable composition labels have not been established.
- **A B0/P1 real-data RMSE improvement percentage:** matched results on a common scale are not available in the preserved summaries; B0 and P1 fit different data representations.
- **Concentration or ppm accuracy:** fitted spectral contributions have not been converted through a verified quantitative calibration.
- **The preserved coefficient-error summary as comprehensive quantitative accuracy:** it excludes zero/nonpositive estimates and uses a different count convention from the reported P1 window-retained amplitudes. It is not a miss-aware concentration metric.
- **Ablation or causal attribution to one model component:** the current comparison evaluates the whole pipeline.
- **Runtime speedup:** the preserved summary has no matched B0 runtime reference for the same comparison.

## Sources

Values were transcribed from these preserved reports; no new fits or model changes were made for this table package:

1. [CSE7752_Reconstruction_Report.md](https://chatgpt.com/library?file_id=libfile_fde3_f-e94811bfa7dc81919564b22bad747a1e_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal): current rebuilt P1 synthetic benchmark, real-data cohorts, and empirical validation. The underlying official run used the unchanged harness, n=200 per synthetic scenario, seed 2026.
2. [CSE7752_Normalized_Decomposition_Notes_ZH.md](https://chatgpt.com/library?file_id=libfile_fde3_f-fe20bac3f36481919be51d184cf37aad_029f2b4c5f88819198d3fa12fbc22d8c&account_id=personal): fixed row-0 reconstruction examples and the common normalization convention.

CSV files contain the same displayed values. Their filenames distinguish cohort summaries from selected-example metrics. Blanks/N/A are not treated as zeros. This package contains no P2 or historical-P1 results.
