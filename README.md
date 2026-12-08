# CSE7752: spectral decomposition

The `Alfred` branch contains the rebuilt P1 solver and the experimental P2 source. P1 is the default. The original B0 implementation, original datasets, and supplied acceptance harness are unchanged.

## Main files

| Path | Purpose |
| --- | --- |
| `src/poisson_decomp.py` | Frozen empirical P1 entry point |
| `src/poisson_decomp_core.py`, `src/forward_model.py` | Poisson inverse solver and detector-response model |
| `configs/`, `tests/`, `tools/` | Frozen configuration, tests, calibration and evaluation |
| [Environment](environment/README.md) | Dependency lock and CPU setup |
| [P1 evaluation](docs/rebuilt_phase1_evaluation.md) | Synthetic and measured-spectrum results |
| [P2 experiment](experiments/phase2/README.md) | Separate source overlay and failed-evaluation status |
| [Result tables](presentation/results_tables/CSE7752_B0_P1_Results_Tables_EN.md) | English tables and metric definitions |
| [Figures](presentation/README.md) | Vector plots, workflows and plotting instructions |
| `results/phase1/`, `results/phase2/` | Saved run evidence |
| `reproducibility/` | Archive manifests, protected-file hashes and omitted-artifact inventory |

## Reproduce P1

Prepare the pinned CPU environment using [environment/README.md](environment/README.md). The archived environment targets CPython 3.12 on Linux x86_64.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu python -m pytest -q tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu python eval/acceptance_eval.py --repo . --n 200 --seed 2026 --out outputs/alfred_new_reproduction
```

Use a new output directory for every run. Publication restored the archived scientific code without rerunning experiments. File-hash and Python-compilation checks were completed; the publication runtime lacked JAX and pytest, so archived test results are not a fresh solver-suite run.

## Current results and limits

P1 passed the original formal performance evaluation and the empirical per-element false-positive target. Its additional 95% confidence-bound criterion did not pass for every element; the profile remains empirical-only. Real-spectrum elemental assignments are provisional, and spectral count shares are not concentrations.

P2 failed both its independent Zn false-positive target and the formal S1 F1 requirement. It remains an experimental result and does not replace P1.

![P1 NIST 1640a decomposition](presentation/compact_nist1640a/plots/NIST1640a_P1_Compact.svg)

## Complete archives

Large calibration caches, derived CSVs, example arrays and high-resolution figures remain in the previously saved complete archives. The Git branch contains scientific source, concise run evidence and vector figures.

- `reproducibility/archive_catalog.json`: archive names, hashes and source revisions.
- `reproducibility/NOT_PUBLISHED_LARGE_ARTIFACTS.json`: omitted files and exact hashes.
- [P1 archive restore](reproducibility/phase1/RESTORE_ARCHIVE.md) and [P2 archive restore](reproducibility/phase2/RESTORE_ARCHIVE.md): complete checkpoint recovery.

The archive manifests describe the original complete archives, not the current pruned documentation tree. Older documentation remains accessible in Git history. Original ink-data labels identify document groups, not element-presence labels; keep instrument settings separate and split by sample when constructing train/test sets.
