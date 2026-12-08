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
python src/signal-decomp.py
JAX_PLATFORMS=cpu python eval/acceptance_eval.py --repo . --n 200 --seed 2026 --out outputs/new_run
```

See [results](docs/RESULTS.md). Use a new output directory for each run.
