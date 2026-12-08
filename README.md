> **Alfred branch:** P1/P2 source, reproducibility evidence and figures are documented in [ALFRED.md](ALFRED.md). P1 is the default; P2 remains experimental.

## How to run code
### Activate conda env
#### conda env create -f requirements.yaml
#### conda activate cse7752
### Run the code
#### python src/synthetic_gen.py
#### python src/signal-decomp.py
#### python src/xrf-inks-reformat.py

## XRF inks data (`data/xrf-inks/`)
`src/xrf-inks-reformat.py` converts the ancient-inks Excel workbook into CSVs laid out like `data/txrf-real-world/*_raw.csv`: `sample, replicate, label`, followed by the same 1300 energy bins (1.5–14.5 keV, 0.01 keV steps). Counts are moved onto the TXRF grid with totals kept unchanged.

### Output files
Each point was measured under 3 instrument settings that aren't comparable, so each setting gets its own file:
- `xrf_inks_exp1_raw.csv`, `exp2`, `exp3`: one file per setting (40 kV filter 3 / 40 kV filter 1 / 15 kV filter 5).
- `xrf_inks_ppm.csv`: element concentrations (ppm) with uncertainties, keyed by `sample`. Blank means below the detection limit.
- `xrf_inks_key.csv`: translates the `sample` and `label` numbers to measurement points and document groups.
- `xrf_inks_spectra.csv`: master copy with all spectra and full metadata. **Live time and the full 0–41 keV range are only here.**

`label`: 0 AGUSTIN GAMARRA, 1 BUJANDA, 2 JOSE DE LA SERNA, 3 MATEO PUMACAHUA, 4 TUPAC AMARU.

### Data fixes
- Spectra are matched to the ppm sheet by timestamp, because read numbers don't line up between the two sheets.
- 4 readings misplaced between document groups in the workbook were relabelled using their point codes.

### Unresolved
- The energy calibration assumes channels are numbered from 1. The source doesn't say, but this puts known peaks in the right place.
- 9 readings have no concentrations. 2 were overwritten in the workbook and 5 (from 2019-01-25) don't match any ppm row.
- These files aren't directly comparable to the TXRF data (different instrument, labels are document groups). Normalise before combining.
- There's no train/test split yet. If one is added, split by `sample`.