# Results

These are saved results from the rebuilt models, not new experiments.

## Synthetic benchmark

Unchanged evaluation harness; 200 spectra per scenario; seed 2026; run without `--strict`.

| Scenario | B0 F1 | P1 F1 | P1 FP/spectrum |
| --- | ---: | ---: | ---: |
| S0: Clean reference | 0.6441 | 0.9674 | 0.005 |
| S1: Fixed response mismatch | 0.6016 | 0.9534 | 0.020 |
| S2: Random response mismatch | 0.6021 | 0.9545 | 0.010 |

P1 passed the enforced evaluation criteria. The 60-second/scenario soft speed target was not met. This is a reference-dictionary synthetic benchmark, not proof of real-data composition accuracy.

## Measured spectra (P1)

| Dataset | Spectra | Median deviance/dof | Median detected elements | Ga detections |
| --- | ---: | ---: | ---: | ---: |
| NIST 1640a | 9 | 306.901 | 11 | 9/9 |
| NIST 1643f | 9 | 114.259 | 11 | 9/9 |
| TXRF training set | 138 | 303.318 | 8 | N/A |

Real-data assignments remain provisional: substantial residual mismatch and incomplete optimization convergence remain. Ga is an internal-standard check. Spectral count shares are not ppm, and a low normalized RMSE does not verify composition.

## Qualification and P2

P1 met the empirical per-element FPR target in 5,000 independent validation spectra; the additional one-sided 95% upper-bound criterion failed for 19/70 elements. Its profile is empirical-only.

P2 remains **not accepted**: S1 F1 was 0.8743 (required 0.90), and Zn validation FPR was 2/1899 = 0.0010532 (target 0.001). Its [source](https://github.com/Reinald0-M/cse7752/tree/14efccea14add68d490651cd2b3ad1a4e2d713d9/experiments/phase2/overlay/) remains in Git history; failure evidence is retained in [phase2/](phase2/).

Detailed metrics are retained in `phase1/`, `phase2/` and `tables/`. Complete cached arrays remain in the previously saved archives. The original B0, input data and acceptance harness are unchanged. This documentation cleanup did not rerun tests or experiments.

Figures are in `figures/`; per-example data are in `decomposition/`. Full real-example arrays remain in the saved archives and must be restored beside their JSON files to regenerate figures.
