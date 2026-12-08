# Replot normalized spectral decomposition

The renderer only reads exported NPZ/JSON display data. It does not import or fit the model. Old count-scale figures remain unchanged in the earlier preliminary package.

Run from this package root with NumPy and Matplotlib installed:

```bash
python src/make_normalized_decomposition_figures.py \
  --case data/real_nist1640a_row0000.npz \
  --case data/real_nist1643f_row0000.npz \
  --case data/real_txrf_train_row0000.npz \
  --case data/synthetic_clean_validation_row0000.npz \
  --out plots_reproduced
```

The output path must not already exist. The renderer validates the common observed-maximum normalization, residual sign, scalar RMSE, component additivity and complete reconstructed-count shares before plotting. It checks that input hashes remain unchanged throughout rendering.

Real curves use the same per-spectrum scale `s=max(observed)` for observations, total fitted mean, every component and derived background. The lower line is `(observed-fitted)/s`; RMSE is `sqrt(mean(residual_normalized**2))` across the entire measured energy window. It is not a sliding-window RMSE curve, an accuracy percentage or a chemical-composition test.

The integrated contribution bars use all reconstructed counts as denominator, including every modeled element and derived background. Top five provisionally detected elements are named; remaining elements form Other. Values are spectral count allocation, not concentration. Rounded printed percentages need not sum to exactly 100 even though unrounded shares do.

The synthetic page uses a different, explicitly labelled coefficient scale: total TRUE retained elemental counts. The same denominator applies to truth and all estimates; fitted coefficients are not separately forced to sum to 100%. No synthetic total fitted spectrum or spectral RMSE is invented. The saved fit's 400-iteration nonconvergence is preserved.

`plots_final/figure_index.json` lists exact input/output hashes. `FINAL_PLOT_QC.json` records final four-page plus overview checks. PDF pages were rendered with both MuPDF and Poppler; all final pages and the overview were visually inspected. Reproducible engine screenshots are internal QC material, not required inputs to replot.
