"""Sanity check of the spectrum<->ppm matching: correlate each ppm row with the spectra of the
reading k steps earlier/later in time. A correct match should peak at k=0."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import inks_norm as I
m, X, ppm = I.m, I.X, I.ppm
LINES = {"Ca": (3.692, 3), "Fe": (6.404, 2), "Cu": (8.048, 2), "Zn": (8.639, 2), "Sr": (14.165, 2), "Pb": (12.614, 2), "K": (3.314, 3), "Mn": (5.899, 2)}
order = (m.groupby("sample").timestamp.max().sort_values())
ids = order.index.to_list(); pos = {t: i for i, t in enumerate(ids)}
res = {}
for el, (c, exp) in LINES.items():
    sel = (m.exposure == exp).to_numpy()
    f = pd.Series(I.net(X[sel], c), index=m["sample"][sel].to_numpy())
    f = f[~f.index.duplicated()]
    d = ppm[["test_id", el]].dropna(); d = d[d[el] > 0]
    row = {}
    for k in (-2, -1, 0, 1, 2):
        xs, ys = [], []
        for t, v in zip(d.test_id, d[el]):
            if t not in pos: continue
            j = pos[t] + k
            if 0 <= j < len(ids) and ids[j] in f.index and f[ids[j]] > 0:
                xs.append(np.log(f[ids[j]])); ys.append(np.log(v))
        row[k] = round(np.corrcoef(xs, ys)[0, 1], 3)
    res[el] = row
print("log-log r between ppm(reading t) and net line area(reading t+k):")
print(pd.DataFrame(res).T.to_string())
# Is the time gap between ppm 'dt' and the spectra consistent? inspect a few TestIDs per day
pp = ppm.dropna(subset=["dt"]).copy(); pp["dt"] = pd.to_datetime(pp["dt"])
tl = m.groupby("sample").timestamp.max(); tl = pd.to_datetime(tl)
pp["lag_s"] = [(r.dt - tl.get(r.test_id, pd.NaT)).total_seconds() if r.test_id in tl.index else np.nan for r in pp.itertuples()]
print("\nppm time minus last-exposure timestamp (s):", pp.lag_s.describe().round(1).to_dict())
