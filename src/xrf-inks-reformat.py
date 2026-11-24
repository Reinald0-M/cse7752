"""
Reformat the ancient-inks XRF workbook into a tidy CSV:
one row per spectrum (sample x exposure), metadata columns first, then one
column per energy bin (keV), matching the layout of the other datasets in data/.

Source workbook layout ("spectra data" sheet) -- spectra are stored *transposed*:
  * 5 blocks side by side, one per historical document group
    (TUPAC AMARU, AGUSTIN GAMARRA, JOSE DE LA SERNA, MATEO PUMACAHUA, BUJANDA).
    Each block starts with a label column ("TestID", "ExposureNum", ...).
  * rows 0-20  : per-spectrum metadata (group, TestID, ExposureNum, Offset, Slope,
                 Livetime, ..., FilterPosition, TimeStamp). Instrument values are
                 stored as integers scaled by 1e6 (LTMult/ColMult = 1e6).
  * rows 21-2068: 2048 channel counts.
  Energy of channel ch = Offset + Slope * ch, ch = 1..2048 [keV] (1-based; verified
  against Ca/Fe/Cu/Zn/Pb line centroids -- 0-based puts every peak ~1 channel low)

The "ppm data" sheet (quantified concentrations) is used only to attach the
measurement-point code ("Numero") and "Material" to each spectrum, joined on
date + read number (TestID "07_24_18 #2" <-> Date 2018-07-24, Read "#2").

Outputs (in data/xrf-inks/):
  xrf_inks_spectra.csv        master file: all 362 spectra, full metadata, native 2048
                              channels (0.0008-41.08 keV, 0.020 keV step), raw counts
  xrf_inks_exp{1,2,3}_raw.csv same layout as data/txrf-real-world/*_raw.csv:
                              sample, replicate, label + the identical 1300 energy columns
                              (1.5016-14.4916 keV, 0.01 keV), one file per acquisition
                              condition, counts rebinned with total counts conserved
  xrf_inks_key.csv            decodes sample/label integers (point code, group, TestID)

Usage:
  python src/xrf-inks-reformat.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IN = ROOT / "data" / "xrf-inks" / "Raw data-ancient inks_16Ene2021.xlsx"
DEFAULT_OUT = ROOT / "data" / "xrf-inks" / "xrf_inks_spectra.csv"
DEFAULT_TXRF_REF = ROOT / "data" / "txrf-real-world" / "test_raw.csv"

N_META_ROWS = 21     # rows 0..20 are metadata
N_CHANNELS = 2048
SCALE = 1e6          # LTMult / ColMult: instrument values are stored x1e6


def excel_time(v):
    """TimeStamp cells are a mix of datetimes and raw Excel serial numbers."""
    if isinstance(v, (int, float, np.floating)) and not pd.isna(v):
        return pd.Timestamp("1899-12-30") + pd.to_timedelta(float(v), unit="D")
    return pd.Timestamp(v)


def load_spectra(xlsx):
    raw = pd.read_excel(xlsx, sheet_name="spectra data", header=None)

    # Label columns mark the start of each block (row 1 == "TestID")
    label_cols = [j for j in raw.columns if raw.iat[1, j] == "TestID"]
    row_names = raw.iloc[:N_META_ROWS, 0].tolist()
    row_names[0] = "group"
    for j in label_cols:  # sanity: every block has the same row layout
        assert raw.iloc[1:N_META_ROWS, j].tolist() == row_names[1:], f"block at col {j} differs"
    data_cols = [j for j in raw.columns if j not in label_cols]

    meta = raw.iloc[:N_META_ROWS, data_cols].T.reset_index(drop=True)
    meta.columns = row_names
    counts = raw.iloc[N_META_ROWS:N_META_ROWS + N_CHANNELS, data_cols].T.reset_index(drop=True)
    counts = counts.apply(pd.to_numeric, errors="raise").astype(np.int64)
    assert counts.shape[1] == N_CHANNELS
    assert (meta["NumData"].astype(int) == N_CHANNELS).all()
    return meta, counts.to_numpy()


def tidy_meta(meta):
    m = pd.DataFrame({
        "sample": meta["TestID"].astype(str),
        "group": meta["group"].astype(str),
        "exposure": meta["ExposureNum"].astype(int),
        "filter_position": meta["FilterPosition"].astype(int),
        "tube_kV": (meta["TubeVoltageSet"].astype(float) / SCALE).round(3),
        "tube_uA": (meta["TubeCurrentSet"].astype(float) / SCALE).round(3),
        "livetime_s": meta["Livetime"].astype(float) / SCALE,
        "realtime_s": meta["Realtime"].astype(float) / SCALE,
        "timestamp": meta["TimeStamp"].map(excel_time),
        "offset_keV": meta["Offset"].astype(float),
        "slope_keV": meta["Slope"].astype(float),
    })
    # TestID "07_24_18 #2" -> date 2018-07-24, read "#2"
    parts = m["sample"].str.extract(r"(\d{2})_(\d{2})_(\d{2}) (#\d+)")
    m["date"] = pd.to_datetime("20" + parts[2] + "-" + parts[0] + "-" + parts[1])
    m["read"] = parts[3]
    return m


def attach_ppm_info(m, xlsx):
    ppm = pd.read_excel(xlsx, sheet_name="ppm data")
    ppm = ppm.assign(date=pd.to_datetime(ppm["Date"]).dt.normalize(),
                     read=ppm["Read"].astype(str).str.strip())
    ppm = ppm[["date", "read", "Numero", "Material"]].rename(
        columns={"Numero": "point_code", "Material": "material"})
    ppm = ppm.drop_duplicates(["date", "read"])
    ppm["material"] = ppm["material"].astype("string")  # mix of years (1792) and text
    out = m.merge(ppm, on=["date", "read"], how="left")
    assert len(out) == len(m)
    return out


# ---------------------------------------------------------------- TXRF-style output
# Acquisition conditions: (exposure, filter_position, tube_kV) -> file suffix.
# Spectra measured under different conditions are not comparable, so (like the
# TXRF real-world data, which is one condition per file) each gets its own file.
CONDITIONS = {
    (1, 3, 40.0): "exp1",    # 40 kV, filter 3
    (2, 1, 40.0): "exp2",    # 40 kV, filter 1
    (3, 5, 14.975): "exp3",  # 15 kV, filter 5 (light elements)
}
# The 4 remaining spectra (read #1 of each day: exposure 1, filter 1, 16.6 uA, no
# ppm entry) are start-of-day instrument checks and are left out of these files.


def rebin(counts, src_centers, src_width, dst_centers, dst_width):
    """Count-conserving rebinning: interpolate the cumulative counts at the new bin
    edges and difference. Total counts in any energy window are preserved."""
    src_edges = np.r_[src_centers - src_width / 2, src_centers[-1] + src_width / 2]
    dst_edges = np.r_[dst_centers - dst_width / 2, dst_centers[-1] + dst_width / 2]
    cum = np.r_[0.0, np.cumsum(counts, dtype=float)]
    return np.diff(np.interp(dst_edges, src_edges, cum))


def write_txrf_style(m, counts, ref_csv, out_dir):
    """Write files laid out exactly like data/txrf-real-world/*_raw.csv:
    sample, replicate, label, <same 1300 energy columns>."""
    ref_cols = pd.read_csv(ref_csv, nrows=0).columns
    e_cols = [c for c in ref_cols if c not in ("sample", "replicate", "label")]
    dst_E = np.array(e_cols, float)
    dst_w = np.median(np.diff(dst_E))

    # integer ids shared across all files: same physical point -> same `sample`
    point = m["point_code"].astype("string").fillna(m["sample"])
    m = m.assign(point=point)
    groups = sorted(m["group"].unique())
    label_of = {g: i for i, g in enumerate(groups)}
    sample_of = {p: i + 1 for i, p in enumerate(pd.unique(m["point"]))}

    ch = np.arange(1, N_CHANNELS + 1)
    written = {}
    for (exp, filt, kv), suffix in CONDITIONS.items():
        sel = ((m["exposure"] == exp) & (m["filter_position"] == filt)
               & np.isclose(m["tube_kV"], kv)).to_numpy()
        sub = m[sel].sort_values("timestamp")
        rows = [rebin(counts[i], r.offset_keV + r.slope_keV * ch, r.slope_keV, dst_E, dst_w)
                for i, r in zip(sub.index, sub.itertuples())]
        out = pd.DataFrame({
            "sample": sub["point"].map(sample_of).to_numpy(),
            "replicate": (sub.groupby("point").cumcount() + 1).to_numpy(),
            "label": sub["group"].map(label_of).to_numpy(),
        })
        out = pd.concat([out, pd.DataFrame(np.vstack(rows), columns=e_cols)], axis=1)
        out = out.sort_values(["label", "sample", "replicate"]).reset_index(drop=True)
        path = out_dir / f"xrf_inks_{suffix}_raw.csv"
        out.to_csv(path, index=False)
        written[path] = out

    # key to decode the integer columns
    key = (m.assign(sample_id=m["point"].map(sample_of), label=m["group"].map(label_of))
             [["sample_id", "point", "label", "group", "material", "sample", "exposure"]]
             .rename(columns={"point": "point_code", "sample": "test_id"})
             .sort_values(["sample_id", "test_id", "exposure"]))
    key.to_csv(out_dir / "xrf_inks_key.csv", index=False)
    return written, label_of


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_IN)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT,
                    help="full-metadata master file (native 0.02 keV grid, raw counts)")
    ap.add_argument("--txrf-ref", type=Path, default=DEFAULT_TXRF_REF,
                    help="CSV whose column layout / energy grid the TXRF-style files copy")
    ap.add_argument("--txrf-dir", type=Path, default=DEFAULT_OUT.parent,
                    help="where to write xrf_inks_exp{1,2,3}_raw.csv and xrf_inks_key.csv")
    args = ap.parse_args()

    meta, counts = load_spectra(args.input)
    m = attach_ppm_info(tidy_meta(meta), args.input).drop(columns=["date", "read"])

    # 1) master file: every spectrum, all metadata, native channels (reference calibration)
    ch = np.arange(1, N_CHANNELS + 1)  # 1-based channel numbers
    ref_offset, ref_slope = m["offset_keV"].median(), m["slope_keV"].median()
    energy = ref_offset + ref_slope * ch
    master = pd.concat([m, pd.DataFrame(counts, columns=[f"{e:.4f}" for e in energy])], axis=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(args.output, index=False)
    print(f"master: {args.output.name}  {master.shape}  "
          f"{energy[0]:.4f}-{energy[-1]:.4f} keV, step {ref_slope:.6f} keV")

    # 2) TXRF-style files: one per acquisition condition, rebinned onto the TXRF grid
    written, label_of = write_txrf_style(m, counts, args.txrf_ref, args.txrf_dir)
    for path, df in written.items():
        e = np.array(df.columns[3:], float)
        print(f"{path.name}: {df.shape}  {e[0]:.4f}-{e[-1]:.4f} keV, "
              f"{df['sample'].nunique()} samples, replicates/sample "
              f"{df.groupby('sample').size().value_counts().sort_index().to_dict()}")
    print("labels:", label_of)
    print("key: xrf_inks_key.csv")


if __name__ == "__main__":
    main()
