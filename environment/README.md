# Reconstruction CPU environment

This environment belongs to the reconstruction, not to the missing historical Phase 1/2 implementations. The original `requirements.yaml` remains unchanged.

`requirements-rebuild-lock.txt` pins 34 packages needed for the reconstruction runtime, data formats, plots, and tests. It includes CPU JAX/jaxlib, optax, pytest, pybaselines, and xraylib 4.3.0. Optional notebooks, seaborn, Plotly, and ffmpeg from the broad original project environment are outside this minimal lock.

## Verified environment

- CPython 3.12.14, Linux x86_64.
- NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0.
- JAX/jaxlib 0.12.1, optax 0.2.9, pytest 9.2.0, pybaselines 1.2.1, xraylib 4.3.0.
- No GPU installation is required. Set `JAX_PLATFORMS=cpu` explicitly.
- The development venv initially inherited existing base packages without modifying them. A second, clean venv was then created without system site packages and installed entirely offline from the locked wheelhouse.
- `offline_restore_verification.json` records the clean offline test. All 34 versions and `pip check` passed. CPU float64 JIT and differentiation worked; original B0 CLI startup also passed. These are environment checks, not solver or model acceptance results.

## Restore offline

The accompanying wheelhouse archive contains `wheelhouse/*.whl`, this lock, and SHA256 metadata. Its binary wheels target CPython 3.12 on Linux x86_64; some require glibc 2.28 or newer. They are not a macOS wheel set.

After checking each wheel against `wheelhouse_manifest.json`, create a fresh environment. Use an empty destination so an existing environment is not replaced:

```bash
python3.12 -m venv /new/path/cse7752-env
/new/path/cse7752-env/bin/python -m pip install --no-index --find-links /absolute/path/wheelhouse --requirement /absolute/path/requirements-rebuild-lock.txt
/new/path/cse7752-env/bin/python -m pip check
```

For another platform, use the lock against the official Python package index and verify compatibility; the archived Linux binary wheels cannot be substituted. Do not silently alter versions to make an install succeed.

For CPU runs, start with one BLAS thread per worker:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu /new/path/cse7752-env/bin/python <entry_point.py>
```

Enable JAX float64 in numerical code before creating arrays. The environment smoke test limited its own Linux CPU affinity to four cores; that was a test resource limit, not an inherent model requirement.

## Files and provenance

- `environment_manifest.json`: actual versions and source index.
- `requirements-rebuild-lock.txt`: complete transitive runtime/test closure on the verified platform.
- `wheelhouse_manifest.json`: wheel filenames, sizes, and SHA256 checksums.
- `offline_restore_verification.json`: clean offline installation and import/JIT checks.

Packages were downloaded from `https://pypi.org/simple`. The archive includes wheels and reproducibility metadata rather than copying a virtual environment with machine-specific absolute paths. The Python interpreter and operating system themselves are not bundled.
