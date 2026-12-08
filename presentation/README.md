# Presentation figures

- `workflow/`: B0/P1 workflow in SVG and PDF, with its drawing script.
- `compact_nist1640a/plots/`: compact P1 NIST 1640a decomposition in SVG and PDF.
- `normalized_decomposition/plots_final/`: measured-spectrum examples and the synthetic coefficient comparison.
- [English result tables](results_tables/CSE7752_B0_P1_Results_Tables_EN.md): captions, metrics and interpretation.

## Display conventions

For each real spectrum, all curves share `s = max(observed)`. The residual is `(observed - fitted)/s`, and RMSE is one scalar over the complete observed window. Component bars show shares of all reconstructed counts, including Other and background; they are not concentrations.

The real examples are fixed original row-0 illustrations, not cohort averages. Element assignments remain provisional. The synthetic coefficient example has no cached fitted spectrum and must not be presented as a spectral reconstruction.

## Replotting

Drawing scripts are retained in each figure directory. Restore omitted NPZ/CSV inputs from the previously saved figure archives before running them; see `reproducibility/NOT_PUBLISHED_LARGE_ARTIFACTS.json` and `reproducibility/archive_catalog.json` at the repository root. Do not refit or overwrite original data merely to change a figure layout.
