# Tutorial
**[Open the tutorial notebook](tutorial.ipynb)**: a runnable walkthrough of synthetic data generation, the B0 and P1 decompositions, and their evaluation.

# How to run

B0: original non-negative Ridge baseline. 

P1: physics-structured Poisson solver.

## Activate conda env

```bash
conda env create -f requirements.yaml
conda activate cse7752
```

## Run the code

```bash
# Generate synthetic data (optional)
python src/synthetic-gen.py --output-dir outputs/synthetic_new

# Original B0
python src/signal-decomp.py

# Reformat XRF ink data (optional)
python src/xrf-inks-reformat.py --output outputs/inks_new/xrf_inks_spectra.csv --txrf-dir outputs/inks_new

# P1 on measured spectra
JAX_PLATFORMS=cpu python src/poisson_decomp.py --sample-fp data/txrf-real-world/nist-1640a-restr.csv --output-dir outputs/p1_nist_new --plots

# B0 vs P1 benchmark
JAX_PLATFORMS=cpu python src/eval/acceptance_eval.py --repo . --n 200 --seed 2026 --out outputs/benchmark_new
```

Run from the repository root and use fresh output paths.

Saved [results](docs/results/RESULTS.md), [figures](docs/results/figures/) and [tables](docs/results/tables/).
[P2 source and experiment tools](https://github.com/Reinald0-M/cse7752/tree/14efccea14add68d490651cd2b3ad1a4e2d713d9) remain in Git history; P2 was not accepted.
