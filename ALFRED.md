# Alfred's spectral inverse-problem work

This branch publishes the reconstructed P1 source and preserves the P2 experiment, evaluation evidence, and presentation assets. These are the rebuilt versions discussed in our report; they are not the missing historical Phase 1/2 source.

## Code and results

| Location | Contents |
| --- | --- |
| `src/poisson_decomp.py` | Default frozen empirical P1 entry point |
| `src/poisson_decomp_core.py`, `src/forward_model.py` | P1 Poisson solver and differentiable detector response |
| `configs/`, `tests/`, `tools/` | Frozen configuration, tests, calibration and evaluation utilities |
| `eval/acceptance_eval.py` | Supplied acceptance harness, unchanged |
| `experiments/phase2/overlay/` | Archived P2 source overlay; bulky derived CSVs retained separately; experimental, not accepted |
| `results/phase1/`, `results/phase2/` | Concise saved run evidence and evaluation summaries |
| `presentation/` | Workflow, English result tables, normalized decomposition figures, compact NIST illustration, and plotting sources/data |
| `reproducibility/` | Archive manifests, protected-file hashes, source revisions, task materials, and publication checks |

The original B0 implementation in `src/signal-decomp.py` and all original data files remain byte-for-byte unchanged. P1 models raw counts using non-negative elemental amplitudes, a jointly fitted background, bounded detector-response parameters, and a Poisson working likelihood. No end-to-end neural network was trained.

The compact real-data example is available as a vector figure:

![P1 NIST 1640a decomposition](presentation/compact_nist1640a/plots/NIST1640a_P1_Compact.svg)

## Current scientific status

The unchanged synthetic evaluation uses 200 spectra per scenario, seed 2026. P1 F1 is 0.9674 / 0.9534 / 0.9545 for S0 / S1 / S2, respectively; B0 F1 is 0.6441 / 0.6016 / 0.6021. See the saved official reports and `presentation/results_tables/` for definitions and limitations.

P1 passed the original formal performance evaluation and the per-element empirical false-positive target. Its additional one-sided 95% confidence-bound condition did not pass for all elements. The frozen profile is explicitly empirical-only; it is not a population-level false-positive guarantee.

P2 is retained as a negative experimental result: its independent Zn false-positive target failed and its formal S1 F1 was below the required threshold. P2 does not replace the default P1 entry point.

Real-spectrum elemental assignments remain provisional. Count shares are not ppm or certified chemical composition. A small peak-normalized reconstruction RMSE alone does not verify element identities or concentration accuracy; substantial count-level mismatch remains.

## Reproduce P1

Use the pinned dependency instructions in `environment/README.md` and `environment/requirements-rebuild-lock.txt`. The archived environment targets CPython 3.12 / Linux x86_64 / CPU; other platforms require matching dependencies and separate verification.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu python -m pytest -q tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu python eval/acceptance_eval.py --repo . --n 200 --seed 2026 --out outputs/alfred_new_reproduction
```

Choose a fresh output directory for every reproduction. The current publication restored archived code without changing the scientific implementation or rerunning calibration/experiments. Python compilation and file-hash checks were performed; a fresh solver-suite run was not performed because the current publication runtime lacks JAX and pytest. Archived test/run evidence is retained and is not relabeled as a new test run.

## Inspect P2 separately

The P2 overlay preserves the exact relative paths from its archived source tree. To inspect it without changing the default P1 tree, start from the original baseline in another worktree and apply that overlay:

```bash
git worktree add --detach ../cse7752-phase2 eb407052d00bbc8ca026a202933d7d8e7fbbb5d6
cp -a experiments/phase2/overlay/. ../cse7752-phase2/
```

Regenerate the derived dictionary in the isolated P2 tree with `python src/build_dictionary.py` using the pinned environment and preserved provenance. The optional full-window ink products can be regenerated with `src/xrf-inks-reformat.py --emax 25`, writing new paths; do not overwrite existing original data. Read the restored P2 `REBUILD_README.md`, its configuration evidence, and `docs/rebuilt_phase2_evaluation.md` before evaluation. Its failed qualification must remain visible; this branch does not convert it into an accepted model.

## Complete archived caches

Large fitted arrays, per-spectrum optimization records, and duplicate run snapshots remain in the complete source/result archives already saved for this project. This Git tree contains concise run evidence, all scientific source overlays, frozen parameters, the original inputs, and vector presentation figures. It does not duplicate the full calibration caches. Bulky derived CSVs, real-example arrays, high-resolution PNGs, and the older historical PDF are retained in the complete archives rather than this branch. `reproducibility/NOT_PUBLISHED_LARGE_ARTIFACTS.json` lists each omitted artifact and its exact hash. The publication scope was reduced after automatic approval review could not process a large payload; no model source was omitted.

`reproducibility/archive_catalog.json` lists exact archive names, SHA-256 digests, source commits, included evidence, and the run members retained only in the complete archives. The original member manifests are retained in `reproducibility/phase1/` and `reproducibility/phase2/`. Historical results are labeled separately and must not be presented as results reproduced by the rebuilt source.

New branch publication is authorized independently of the older archive notes saying that no remote push had yet occurred. No PR or merge into `main` is part of this publication.
