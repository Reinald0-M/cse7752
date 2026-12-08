# Task: physics-consistent Poisson decomposition for the cse7752 (T)XRF pipeline

You are working in the `cse7752` repository (CSE 7752 course project: decomposing (T)XRF spectra into elemental contributions using measured Bruker TXRF single-element standards). The current decomposition (`src/signal-decomp.py`, called **B0** below) has been analyzed. The defects, numbers and prototype code are in the materials folder next to this file. Your job is to build a replacement solver and the supporting forward model, prove it on an independent acceptance harness, and report.

## Read first, in this order

1. `materials/FINDINGS.md`: defects D1–D6 with evidence, experiment results, real-data observations, open questions.
2. `materials/eval/acceptance_eval.py`: the referee. Read its docstring for the `decompose()` contract and the scenarios.
3. `materials/reference/`: prototypes (`exp_detect.py`, `exp_nuisance.py`, `poisson_decomp_v1_contract_stub.py`). Use them for ideas, not as production code.
4. `materials/data_notes/line_energies_xraylib.csv`: line and edge energies for all 70 dictionary elements (xraylib 4.3.0).
5. The repo itself: `README.md`, `src/*.py`, `requirements.yaml`, `data/` layout.

## Ground rules

- **Before writing code, write `PLAN.md`** at the repo root. It should cover your understanding of the problem, the module layout, the exact interfaces, how you will optimize the nuisance parameters, and the risks. If a human is available, stop and wait for approval. Otherwise continue and keep the plan updated.
- Work on a new git branch `poisson-decomp`. Commit at the end of each phase with a descriptive message. Do not push or open a PR unless told to.
- **Keep B0 intact.** Do not change the behavior of `src/signal-decomp.py`; it is the baseline. Changes to `src/synthetic-gen.py` and `src/xrf-inks-reformat.py` must be additive: new CLI flags whose defaults reproduce the current outputs exactly. You may edit `requirements.yaml` and `README.md`.
- **Never overwrite existing files in `data/`.** Write new data products under new filenames, and run outputs under `outputs/`.
- **The harness is the referee.** Copy `materials/eval/acceptance_eval.py` to `eval/acceptance_eval.py` in the repo unchanged. Do not edit its scenarios, seeds or thresholds. If you think a threshold is wrong, say so in the report. Do not tune hyperparameters by repeatedly checking the harness seeds. Tune on your own generator with different seeds, then run the harness.
- Do not evaluate only on data produced by your own forward operator; that is defect D1, the inverse crime.
- **Never invent reference values**, such as NIST certified concentrations or line intensities. Get them from xraylib or an official source and record the source, or leave a clearly marked TODO.
- Keep everything deterministic with explicit seeds. CPU only. Use what is already in `requirements.yaml` (numpy, scipy, jax, optax, pybaselines, scikit-learn). Add `xraylib` (conda-forge) and `pytest` if you need them.

## Phase 0: reproduce the baseline (no source changes)

- Create the conda env from `requirements.yaml`. Run `python eval/acceptance_eval.py --repo . --only baseline --n 200` and save the printed table to `outputs/phase0_baseline.txt`.
- Expected order of magnitude (n=60 check run): B0 F1 ≈ 0.67 / 0.62 / 0.58 on S0 / S1 / S2, with 1.9–2.9 false positives per spectrum.

## Phase 1 (required): forward model, solver, perturbed generator

### 1.1 `src/forward_model.py`

These are pure functions on a uniform energy grid, shared by the solver and the generator. All must be count-conserving, apart from counts lost off the grid edges.

- `resample(counts, src_E, dst_E)`: count-conserving rebin, using the same cumulative-sum method as `rebin()` in `xrf-inks-reformat.py`.
- `recalibrate(u, E, offset_keV, gain)`: a photon at true energy e is recorded at e·(1+gain)+offset.
- `broaden(u, E, a, b)`: extra Gaussian width with Fano form σ²(E) = a + b·E, where a, b ≥ 0.
- `si_escape(u, E, frac)`: moves the fraction `frac` of counts above the Si K edge (1.839 keV) down by 1.740 keV.
- `low_energy_tail(u, E, frac, tau_keV)`: one-sided exponential tail toward lower energy.
- Optional, Phase 2: `pileup(u, E, frac)`, sum peaks of the strongest lines.

Each operator must be differentiable in JAX, or have a JAX twin.

### 1.2 `src/poisson_decomp.py`

A new solver with a CLI mirroring `signal-decomp.py` (`--sample-fp`, `--standards-fp`, `--output-dir`) and a Python API that exactly matches the harness contract:

```python
decompose(counts: np.ndarray,      # (n, n_bins) RAW counts: no baseline subtraction, no normalization
          energy_keV: np.ndarray,  # (n_bins,) any uniform grid; resample the dictionary to it
          config: dict | None = None) -> dict
# returns: elements (list[str], element level), coef (n, n_el) net counts, stderr (n, n_el),
#          present (n, n_el) bool, deviance (n,), dof (n,), nuisance (list[dict], one per spectrum)
```

Required behavior:

1. **Likelihood**: Poisson NLL on raw counts, with nonnegative coefficients. Multiplicative EM updates (see the reference) are a good inner solver.
2. **Background**: fitted jointly, not pre-subtracted. Use nonnegative B-spline atoms; the reference uses 12 knots, cubic. No asls, no clipping.
3. **Nuisance parameters per spectrum**: offset (±50 eV), gain (±1 %), extra width (a, b ≥ 0; σ ≤ 60 eV at 6.4 keV), Si-escape fraction (0–5 %), low-energy tail fraction (0–10 %). Fit them to minimize deviance, for example by alternating EM on the coefficients with gradient or line-search steps on the nuisance parameters, using JAX and optax. **Do not grid-search the full product.** The reference grid (V3) needs ~5 min for 300 spectra and only works when the grid contains the truth.
4. **Detection**:
   - Compute Fisher-information z-scores on the active set at the optimum.
   - Then run backward elimination inside coherent clusters of atoms (cosine > 0.8 on the fitting grid, e.g. Cl/Rh/Ru, S/Mo/Pb, As/Pb) using a likelihood-ratio or ΔBIC criterion.
   - Apply a quasi-Poisson correction: scale variances by φ = max(1, deviance/dof) before thresholding. On real data deviance/dof is currently 100–300, so uncorrected z-scores are meaningless.
   - **No thresholds relative to the largest coefficient.**
   - Calibrate the z threshold on clean synthetic null elements from your own generator so that the false-positive rate is ≤ 1e-3 per absent element.
5. **Outputs**: coefficients in counts, not fractions, with standard errors. The CLI writes `decomposition.csv` (per spectrum: coef, stderr, z and present for each element; nuisance values; deviance; dof) and optional residual plots.
6. **Speed**: vectorize across spectra. Target ≤ 60 s per harness scenario (n=200) on a laptop CPU.

### 1.3 `src/synthetic-gen.py`: perturbed generation (additive flags)

- Add `--perturb` with per-parameter ranges (offset, gain, width, escape, tail, background shape). Draw values per spectrum using `forward_model.py`.
- Write the ground truth for every spectrum: element net counts (not only fractions) and the nuisance values.
- With no flags, the output must be identical to the current file for the same seed.

### 1.4 Tests (`tests/`, pytest)

- Operators conserve counts (relative error < 1e-6 away from edges). Escape counts land at E − 1.740 keV. Broadening increases the second moment by σ². An offset moves the centroid by the offset.
- Noiseless recovery: on noiseless clean mixtures, coefficients are recovered within 1e-3 relative. On a noiseless S1-like spectrum, the nuisance is recovered within ±2 eV (offset) and ±3 eV (σ at 6.4 keV).
- Null calibration: on clean synthetic data from your generator, the false-positive rate per absent element is ≤ 1e-3.

### Phase 1 acceptance

- `python eval/acceptance_eval.py --repo . --n 200` exits 0. The hard thresholds are: S0 F1 ≥ 0.90; S1 F1 ≥ 0.90 with ≤ 0.5 false positives per spectrum; Ga detected in ≥ 95 % of NIST spectra.
- Report the S2 numbers (target with `--strict`: F1 ≥ 0.85, ≤ 1.0 false positives per spectrum).
- All tests pass.

## Phase 2 (required after Phase 1 passes): dictionary and data

### 2.1 `src/build_dictionary.py`

Writes `data/txrf-bruker-standards/txrf_std_dict_v2.csv` plus `dict_v2_provenance.json`. The original CSV stays untouched.

- **One atom per series** (e.g. `Pb_L`, `Pb_M`, `Mo_K`, `Mo_L`) instead of raw-count sums (defect D4b). Aggregate to element level in `decompose()` outputs: sum the coefficients and propagate the covariance into the standard errors.
- Optionally add a weak prior tying series ratios, with the expected direction taken from xraylib. Document how you did it.
- **Rh_L and Ru_L** (defect D4a): exclude them, or rebuild them from xraylib line energies and relative rates, using a detector response (peak shape, Fano width) fitted on clean standards such as Fe_K, Cu_K and Zn_K. Record which option you chose and why.
- Flag atoms with < 5 % of their area on a target grid (e.g. Mg on 1.5–14.5 keV) and drop them for that grid.
- Make the candidate element list configurable per dataset via YAML. Do not remove elements just to improve metrics; every exclusion needs a physical reason written in the provenance file.

### 2.2 Residual-driven atom discovery (diagnostic script)

For the NIST and TXRF train spectra:
- list the energies of the largest structured deviance residuals;
- match them against line energies, Si-escape positions (E − 1.740 keV) and sum-peak positions;
- propose atoms or effects that lower deviance/dof.

Put the findings in the report.

### 2.3 `src/xrf-inks-reformat.py` (additive flag)

`--emax` writes new files (e.g. `xrf_inks_exp1_full_raw.csv`) that keep the 40 kV beams up to ~25 keV, so the Rh Kα Compton and Rayleigh scatter peaks are retained (defect D5). The existing outputs stay unchanged.

### Phase 2 acceptance

- The harness still exits 0.
- On NIST and TXRF train, report median deviance/dof and the median number of detected elements per spectrum, before vs after Phase 2. The reference V1 values are deviance/dof 116–314 and 32–42 elements per spectrum; both should fall substantially.

## Phase 3 (optional; only if explicitly asked)

- Quantify the NIST SRMs with the Ga internal standard: concentration ∝ c_Ga · (N_i/N_Ga) · (S_Ga/S_i).
  - Fit a smooth relative sensitivity curve S(Z) with a physics prior (photoabsorption, fluorescence yield, line fraction, detector efficiency from xraylib).
  - Validate leave-one-SRM-out.
- Certified values go in `data/txrf-real-world/nist_certified_values.csv`, copied by a human or from the official NIST certificate PDFs, with the source recorded. Never type them from memory.
- Optional: symbolic regression (PySR) on the residual of S(Z).

## Out of scope

- Do not treat the inks ppm (Innov-X) values as ground truth or train a concentration regressor on them (FINDINGS section 5).
- No deep end-to-end models in this task.

## Final deliverable: `outputs/agent-report.md`

1. A harness table of B0 vs NEW on S0/S1/S2, with precision, recall, F1, false positives per spectrum, recall by abundance bin, coefficient error, runtime and deviance/dof.
2. Real data: NIST and TXRF train deviance/dof, detected elements per spectrum, and residual plots for 3 NIST spectra.
3. The files added or changed, with one line each.
4. The decisions you made and why: the nuisance optimizer, the detection threshold calibration, and the dictionary choices.
5. Known limitations and the answers you still need from the team (FINDINGS section 6).
