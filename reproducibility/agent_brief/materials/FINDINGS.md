# Findings behind the task (analysis of cse7752-main, 2026-11-27/28)

Every number below can be reproduced with the scripts in `reference/` (see `reference/README.md`) or with `eval/acceptance_eval.py`.

## 1. What the current pipeline does

- `src/synthetic-gen.py`: sums the raw Bruker standards per element (K+L+M files added as raw counts), normalizes each to unit area, draws Si + 1–7 other elements with Dirichlet fractions, scales to a log-uniform total, adds a quadratic baseline (0–5 % of peak max), applies Poisson noise.
- `src/signal-decomp.py` (baseline **B0**): `np.interp` onto the standards grid → `pybaselines` asls (`lam=1e6, p=0.01`) → `clip(≥0)` → divide by total counts → `Ridge(alpha=1e-6, positive=True, fit_intercept=False)` on unit-area templates → "present" if weight ≥ 10 % of the largest weight. Outputs fractions of weight, not counts.
- `src/xrf-inks-reformat.py`: count-conserving rebin of the inks spectra onto the TXRF grid (1.5–14.5 keV, 0.01 keV).

## 2. Defects

| id | defect | evidence |
|---|---|---|
| D1 | **Inverse crime**: the default evaluation data are generated from the same templates used in the fit. | `synthetic-gen.py` + `signal-decomp.py` defaults. Section 3: a Poisson model looks excellent on such data and collapses under a small, realistic mismatch. |
| D2 | Preprocessing discards Poisson statistics: clip-after-baseline biases low-count bins upward, sum-normalization removes absolute counts; unweighted LS is dominated by high-count bins. Ridge with `alpha=1e-6` is effectively NNLS (L2, not the sparse model described in the proposal). | code |
| D3 | Relative detection rule (≥10 % of max weight) misses trace elements whenever a major element is present. | B0 recall for elements with <2 % count share: 0.04–0.12 (Section 3). |
| D4a | **Rh_L and Ru_L standards are dominated by a Cl Kα-like peak.** | Main peaks: Rh_L 2.632 keV, Ru_L 2.612 keV, Cl_K 2.622 keV. Expected Rh Lα1 2.697, Ru Lα1 2.558 keV (xraylib). Cosine similarity on the 1.5–14.5 keV grid: Cl–Ru 0.96, Cl–Rh 0.93. Pd_L is fine (2.842 / 3.002 keV vs Pd Lα/Lβ). |
| D4b | **K/L/M series are merged by adding raw counts of separate measurements**, so the series ratio inside an atom is arbitrary. | Totals per raw file: Mo_K 4.33 M + Mo_L 6.96 M; Pb_L 41.0 M + Pb_M 2.00 M; As_K 45.7 M + As_L 25.7 k; U_L 14.6 M + U_M 2.37 M (21 elements are merged this way). Pb Mα1 (2.348 keV) sits on S Kα (2.308) and Mo Lα1 (2.293): S–Mo cosine 0.946. |
| D4c | Other near-collinear atoms. | As–Pb 0.77 (As Kα 10.544 vs Pb Lα1 10.551 keV; separable only via Pb Lβ1 12.614 / As Kβ1 11.726). |
| D4d | Mg has no counts at ≥1.5 keV (Mg Kα 1.25 keV) and Y keeps only 4.7 % of its area there (Y K lines >14.9 keV): (near-)empty atoms on the measured TXRF/inks grid. No atoms for scatter, Si escape or pile-up. | `coherence.py` |
| D5 | The inks rebin to 1.5–14.5 keV drops **85 % (exp1, 40 kV, filter 3) and 90 % (exp2, 40 kV, filter 1)** of all counts, including the Rh Kα Compton (~18.8 keV) and Rayleigh (20.2 keV) scatter peaks and Rh Kβ (22.7 keV). exp3 (15 kV) loses 0.2 %. The full range survives only in `xrf_inks_spectra.csv`. | condition-filtered recount |
| D6 | Minor: `load_samples` uses `np.interp` (not count conserving; the raw standards grid starts at −0.9584 keV vs −0.96 keV on the CSV grid); comment "max bin normalize" describes sum normalization; README runs `src/synthetic_gen.py` but the file is `synthetic-gen.py`. | code |

## 3. Synthetic experiments

### 3a. Original analysis (n = 300, seed 7, generator = repo-like, all 70 atoms)

Perturbed = +15 eV offset, +25 eV extra Gaussian sigma, 1 % Si escape, unknown to the fit.

| method | clean F1 | clean trace recall | perturbed F1 | perturbed FP / spectrum |
|---|---|---|---|---|
| B0 (repo) | 0.644 | 0.04 | 0.606 | 2.87 |
| V1 Poisson EM + joint nonneg B-spline background + Fisher z>10 | 0.945 | 0.69 | 0.415 | 10.7 |
| V3 = V1 + per-spectrum (offset, extra sigma, escape) chosen by deviance on a grid | — | — | **0.953** | 0.24 |

V3 recovered the true nuisance values in 299/300 spectra. Its grid contains the true values (best case), and it takes ~5 min for 300 spectra, which is too slow. B0 false positives cluster on the coherent atoms (Cl 23, Rh 19, Pb 18 in the clean run).

### 3b. Acceptance harness check (n = 60, `eval/acceptance_eval.py`, V1 wrapped to the contract)

| scenario | B0 F1 | B0 FP/spec | V1 F1 | V1 FP/spec | V1 deviance/dof |
|---|---|---|---|---|---|
| S0 clean | 0.671 | 1.85 | 0.972 | 0.00 | 1.02 |
| S1 fixed perturbation | 0.616 | 2.93 | 0.440 | 9.90 | 11.1 |
| S2 random perturbation | 0.582 | 2.82 | 0.535 | 5.95 | 5.45 |

On S0 V1 recovers the counts of elements with ≥2 % share with a median |log error| of 0.003. Reduced deviance (deviance/dof) ≈ 1 means the forward model is complete. Values ≫ 1 flag missing physics and mean Fisher z-scores are too optimistic.

## 4. Real data

- **NIST 1643f / 1640a TXRF spectra contain a Ga internal standard**: strong peaks at 9.24 keV (Ga Kα) and 10.26 keV (Ga Kβ). Certified values are not in the repo; they must come from the NIST certificates.
- V1 on real data: NIST deviance/dof 116 (1643f) and 314 (1640a), TXRF train 314; median 39–42 (NIST) and 32 (train) elements "detected" per spectrum. The real mismatch is much larger than the synthetic perturbations, so reduced deviance and the number of spurious detections are the main real-data metrics.
- TXRF train/test: 46 samples × 3 replicates (train), labels 0/1/2 (meaning not documented in the repo); split is by sample.
- Spectra of Bruker standards and TXRF real data have similar resolution (Fe Kα FWHM ≈ 0.13–0.14 keV), so resolution mismatch alone is small.

## 5. Inks labels (Innov-X ppm) are not a usable regression target in this phase

- Instrument: Olympus DELTA DP6000 handheld, soil mode, Rh anode, SDD; three beams 40 kV/40 kV/15 kV (dataset paper, Heritage Science 2021, doi:10.1186/s40494-021-00619-9). Not TXRF.
- Log-log correlation of the ppm label with the element's own net line area, best of five normalizations (raw, live time, total 1.5–14.5 keV, Compton, scatter): Ca 0.91, Pb 0.90, Sr 0.84, Zn 0.70, Fe 0.69, Cu 0.59, Ti 0.53, K 0.48, Mn 0.33. Compton normalization is not consistently best.
- Leave-one-document-out R² (log ppm from own line): Ca 0.76, Pb 0.66, Zn 0.60, Sr 0.45, Fe 0.36, Cu 0.32, K/Ti/Mn < 0. Adding all lines + scatter + live time (Lasso) makes most elements worse.
- Label counting uncertainty is small (median relative error Fe 1.0 %, Mn 1.4 %, Ca 0.5 %), so it does not explain the gap.
- Pairing check: for Zn, Fe, Cu the own spectrum correlates best with the label (k = 0). For Ca, Sr, Pb, K, Mn a neighbouring reading correlates as well or better. Neighbours are often repeats of the same point, so this is not proof of misalignment. The timestamp pairing should still be re-checked against `point_code` by a human.

Use the inks data for detection and as a real-world mismatch stress test, not for concentration regression.

## 6. Open questions for the team (do not guess)

1. Meaning of TXRF real-world labels 0/1/2 and of NIST sample ids 1/3/5.
2. NIST certified mass fractions (to be copied from the official certificates, with source).
3. Whether the Rh_L/Ru_L standards can be re-measured or must be rebuilt from line data.
