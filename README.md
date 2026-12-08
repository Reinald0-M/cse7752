# How to run

Elemental spectral decomposition from a reference dictionary.

- **B0:** original non-negative Ridge baseline.
- **P1:** physics-structured Poisson solver (default).
- **P2:** experimental source in `experiments/phase2/overlay/`; not accepted.

## Setup (Python 3.12, Linux)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r environment/requirements-rebuild-lock.txt
```

## Run

```bash
# Generate synthetic mixtures (optional)
python src/synthetic-gen.py --output-dir outputs/synthetic_new

# Run the original B0
python src/signal-decomp.py

# Prepare XRF ink data (optional; write new files)
python src/xrf-inks-reformat.py --output outputs/inks_new/xrf_inks_spectra.csv --txrf-dir outputs/inks_new

# Run P1 on measured spectra
JAX_PLATFORMS=cpu python src/poisson_decomp.py --sample-fp data/txrf-real-world/nist-1640a-restr.csv --output-dir outputs/p1_nist_new --plots

# Compare B0 and P1 using the fixed evaluation harness
JAX_PLATFORMS=cpu python eval/acceptance_eval.py --repo . --n 200 --seed 2026 --out outputs/benchmark_new
```

Use fresh output paths. The benchmark has its own synthetic generator; data preparation is optional. See [results](results/RESULTS.md).

Saved figures and tables: `results/figures/` and `results/tables/`.
