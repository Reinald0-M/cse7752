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

The "ppm data" sheet (instrument-quantified concentrations, one row per reading) is
matched to spectra by time: its Time is the end of the reading (<= 60 s after the
last exposure's TimeStamp).
(Read numbers are NOT usable: they restart mid-day and are offset from TestIDs in 2019.)

Outputs (in data/xrf-inks/):
  xrf_inks_spectra.csv        master file: all 362 spectra, full metadata, native 2048
                              channels (0.0008-41.08 keV, 0.020 keV step), raw counts
  xrf_inks_exp{1,2,3}_raw.csv same layout as data/txrf-real-world/*_raw.csv:
                              sample, replicate, label + the identical 1300 energy columns
                              (1.5016-14.4916 keV, 0.01 keV), one file per acquisition
                              condition, counts rebinned with total counts conserved
  xrf_inks_key.csv            decodes sample/label integers (point code, group, TestID)
  xrf_inks_ppm.csv            element concentrations (ppm) + uncertainties per reading,
                              keyed by the same `sample` integers; NaN = below LOD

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
        "timestamp": meta["TimeStamp"].map(excel_time).astype("datetime64[ns]").dt.round("s"),
        "offset_keV": meta["Offset"].astype(float),
        "slope_keV": meta["Slope"].astype(float),
    })
    return m


def load_ppm(xlsx):
    """Clean the "ppm data" sheet: drop repeated header rows, build a datetime,
    turn "<LOD" into NaN, drop the duplicated Ag column."""
    ppm = pd.read_excel(xlsx, sheet_name="ppm data")
    ppm = ppm[ppm["Read"].astype(str).str.startswith("#")].copy()  # drops pasted header rows
    el = ppm.columns[ppm.columns.get_loc("S"):]
    ppm[el] = ppm[el].apply(pd.to_numeric, errors="coerce")       # "<LOD" -> NaN
    ppm["dt"] = pd.to_datetime(ppm["Date"].astype(str).str[:10] + " " + ppm["Time"].astype(str),
                               errors="coerce").astype("datetime64[ns]")
    if ppm["Ag"].equals(ppm["Ag.1"]) and ppm["Ag +/-"].equals(ppm["Ag +/-.1"]):
        ppm = ppm.drop(columns=["Ag.1", "Ag +/-.1"])
    ppm = ppm.drop(columns=[c for c in ppm.columns if str(c).startswith("Unnamed")])
    ppm = ppm.rename(columns={c: c.replace(" +/-", "_err") for c in ppm.columns})
    return ppm.rename(columns={"Numero": "point_code", "Material": "material", "Codigo": "codigo"})


def attach_ppm_info(m, ppm):
    """Match each reading (TestID) to its ppm row by time. The ppm Time is the END of
    the reading: equal to the last exposure's TimeStamp for full 3-exposure readings,
    20-35 s after it for readings cut short. So: first ppm row within 60 s at/after the
    last exposure. Read numbers can't be used: the instrument counter restarts mid-day
    and is offset from the spectra TestIDs in 2019."""
    last = (m.groupby("sample", sort=False)
              .agg(group=("group", "first"), t_last=("timestamp", "max")).reset_index())
    hits = pd.merge_asof(last.sort_values("t_last"),
                         ppm.dropna(subset=["dt"]).sort_values("dt")
                            [["dt", "Read", "point_code", "material", "codigo"]],
                         left_on="t_last", right_on="dt", direction="forward",
                         tolerance=pd.Timedelta("60s"))
    ok = hits["dt"].notna()
    nxt = hits["t_last"].shift(-1)  # sanity: never reach into the next reading
    assert (hits.loc[ok, "dt"] < nxt[ok].fillna(pd.Timestamp.max)).all()
    assert not hits.loc[ok, "dt"].duplicated().any(), "ppm row matched twice"
    # The spectra sheet's group blocks are misplaced at 4 block boundaries (e.g. TestID
    # 01_17_19 #14 sits in the JOSE DE LA SERNA block but is point A10P2D10, AGUSTIN
    # GAMARRA). The ppm sheet's per-reading group (consistent with the point-code
    # prefix) is authoritative wherever a reading matched.
    fix = ok & hits["codigo"].notna() & (hits["codigo"] != hits["group"])
    if fix.any():
        print(f"group corrected from ppm sheet for {fix.sum()} readings: "
              + ", ".join(f"{r.sample} {r.group} -> {r.codigo}" for r in hits[fix].itertuples()))
    hits["group_ppm"] = hits["codigo"].where(ok & hits["codigo"].notna())
    hits["material"] = hits["material"].astype("string")  # mix of years (1792) and text
    hits = hits.rename(columns={"dt": "ppm_dt"})[["sample", "ppm_dt", "point_code", "material", "group_ppm"]]
    out = m.merge(hits, on="sample", how="left", validate="many_to_one")
    out["group"] = out.pop("group_ppm").fillna(out["group"])
    return out


def write_ppm(m, ppm, sample_of, path):
    """Concentrations (ppm) + uncertainties, one row per matched reading, keyed by the
    same `sample` integers as the spectra files. NaN = below LOD / not reported."""
    link = m.dropna(subset=["ppm_dt"]).drop_duplicates("sample")
    link = link.assign(sample_id=link["point"].map(sample_of))[["ppm_dt", "sample_id", "sample"]]
    out = ppm.merge(link, left_on="dt", right_on="ppm_dt", how="inner")
    el = list(ppm.columns[ppm.columns.get_loc("S"):])
    out = out.rename(columns={"sample": "test_id"})
    out = out[["sample_id", "test_id", "point_code", "codigo"] + el]
    out = out.rename(columns={"sample_id": "sample", "codigo": "group"})
    out.sort_values(["sample", "test_id"]).to_csv(path, index=False)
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
    return written, label_of, sample_of, m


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
    ppm = load_ppm(args.input)
    m = attach_ppm_info(tidy_meta(meta), ppm)

    # 1) master file: every spectrum, all metadata, native channels (reference calibration)
    ch = np.arange(1, N_CHANNELS + 1)  # 1-based channel numbers
    ref_offset, ref_slope = m["offset_keV"].median(), m["slope_keV"].median()
    energy = ref_offset + ref_slope * ch
    master = pd.concat([m.drop(columns="ppm_dt"), pd.DataFrame(counts, columns=[f"{e:.4f}" for e in energy])], axis=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(args.output, index=False)
    print(f"master: {args.output.name}  {master.shape}  "
          f"{energy[0]:.4f}-{energy[-1]:.4f} keV, step {ref_slope:.6f} keV")

    # 2) TXRF-style files: one per acquisition condition, rebinned onto the TXRF grid
    written, label_of, sample_of, m = write_txrf_style(m, counts, args.txrf_ref, args.txrf_dir)
    conc = write_ppm(m, ppm, sample_of, args.txrf_dir / "xrf_inks_ppm.csv")
    for path, df in written.items():
        e = np.array(df.columns[3:], float)
        print(f"{path.name}: {df.shape}  {e[0]:.4f}-{e[-1]:.4f} keV, "
              f"{df['sample'].nunique()} samples, replicates/sample "
              f"{df.groupby('sample').size().value_counts().sort_index().to_dict()}")
    print("labels:", label_of)
    print(f"xrf_inks_ppm.csv: {conc.shape}  ({len(ppm)} ppm rows, {len(ppm) - len(conc)} unmatched)")
    print(f"readings without a ppm match: {m.loc[m.ppm_dt.isna(), 'sample'].nunique()}")
    print("key: xrf_inks_key.csv")


if __name__ == "__main__":
    main()
