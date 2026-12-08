# Reference prototypes (evidence, not production code)

These scripts produced the numbers in `../FINDINGS.md`. Read them for ideas; do not copy them into `src/` unchanged.
Run from any folder with the repo root as the first argument, e.g. `python exp_detect.py /path/to/cse7752 300`.
Needs numpy, scipy, pandas, scikit-learn, pybaselines.

| file | content | runtime |
|---|---|---|
| `exp_detect.py` | B0 (repo method, imported from `src/signal-decomp.py`) vs V1 (Poisson EM + joint nonneg B-spline background + Fisher z) on clean and perturbed synthetic spectra; also defines `perturb()` | ~1 min for n=300 |
| `exp_nuisance.py` | V3: V1 + per-spectrum offset / extra sigma / escape chosen by deviance on a grid (slow, grid contains the truth) | ~5 min for n=300 |
| `poisson_decomp_v1_contract_stub.py` | V1 wrapped to the `decompose()` contract of `eval/acceptance_eval.py`; passes S0, fails S1/S2. A starting skeleton only | seconds |
| `coherence.py` | cosine similarity of dictionary atoms on the 1.5–14.5 keV grid, conditioning, empty atoms | seconds |
| `inks_norm.py` | which normalization of net line areas best tracks the Innov-X ppm (log-log r) | seconds |
| `inks_monomial.py` | power-law label model, leave-one-document-out R^2 | ~1 min |
| `inks_align.py` | spectrum↔ppm pairing check with time shifts | seconds |

Caveat: `inks_norm.py` selects beams by `exposure` only (it also picks up the 4 start-of-day check spectra in exposure 1); the repo's reformat selects by (exposure, filter, kV). The 85 %/90 % range-loss figures in FINDINGS use the repo's selection.
