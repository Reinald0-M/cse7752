"""Which normalization of the raw inks spectra best explains the instrument (Innov-X) ppm labels?
Net Ka peak area via ROI with linear side-band background; correlation in log-log space."""
import sys, numpy as np, pandas as pd
R = sys.argv[1]
m = pd.read_csv(f"{R}/data/xrf-inks/xrf_inks_spectra.csv", low_memory=False)
ecols = [c for c in m.columns if c.replace('.', '', 1).isdigit()]
E = np.array(ecols, float); X = m[ecols].to_numpy(float)
ppm = pd.read_csv(f"{R}/data/xrf-inks/xrf_inks_ppm.csv")

def roi(x, lo, hi):
    return x[:, (E >= lo) & (E < hi)].sum(1)

def net(x, c, hw=0.15, side=0.12):
    peak = roi(x, c - hw, c + hw)
    w = ((E >= c - hw) & (E < c + hw)).sum()
    l = roi(x, c - hw - side, c - hw) / max(((E >= c - hw - side) & (E < c - hw)).sum(), 1)
    r = roi(x, c + hw, c + hw + side) / max(((E >= c + hw) & (E < c + hw + side)).sum(), 1)
    return peak - w * (l + r) / 2

LINES = {"K": (3.314, 3), "Ca": (3.692, 3), "Ti": (4.511, 3), "Mn": (5.899, 1), "Fe": (6.404, 1),
         "Cu": (8.048, 1), "Zn": (8.639, 1), "Rb": (13.395, 2), "Sr": (14.165, 2), "Pb": (12.614, 2)}
rows = []
for el, (c, exp) in LINES.items():
    sub = m[m.exposure == exp].set_index("sample"); xs = X[(m.exposure == exp).to_numpy()]
    feats = pd.DataFrame({
        "net": net(xs, c),
        "live": sub["livetime_s"].to_numpy(),
        "total_1.5-14.5": roi(xs, 1.5, 14.5),            # what the repo's sum-normalization uses
        "compton": roi(xs, 18.3, 19.4),                   # Rh Ka Compton (40 kV beams)
        "scatter_hi": roi(xs, 10.0, 14.0) if exp == 3 else roi(xs, 19.9, 20.5),  # 15 kV: continuum / 40 kV: Rayleigh
    }, index=sub.index)
    d = ppm[["test_id", el]].dropna().set_index("test_id").join(feats, how="inner")
    d = d[(d.net > 0) & (d[el] > 0)]
    y = np.log(d[el])
    cand = {"net counts": d.net, "net/livetime": d.net / d.live, "net/total(1.5-14.5)": d.net / d["total_1.5-14.5"],
            "net/Compton": d.net / d.compton, "net/scatter": d.net / d.scatter_hi}
    if exp == 3: cand.pop("net/Compton")
    res = {k: np.corrcoef(np.log(v.clip(lower=1e-12)), y)[0, 1] for k, v in cand.items()}
    slope = {k: np.polyfit(np.log(v.clip(lower=1e-12)), y, 1)[0] for k, v in cand.items()}
    best = max(res, key=res.get)
    rows.append({"el": el, "beam": exp, "n": len(d), **{k: round(v, 3) for k, v in res.items()},
                 "best": best, "log-log slope(best)": round(slope[best], 2)})
print(pd.DataFrame(rows).to_string(index=False))
