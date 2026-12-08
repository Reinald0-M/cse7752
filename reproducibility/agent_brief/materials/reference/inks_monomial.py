"""Power-law ('dimensional-analysis') model of the instrument label:
log ppm_i = b + sum_j p_j log x_j, x_j = net line areas of all elements in all beams + scatter peaks + livetime.
Compare grouped-CV R^2: own line only vs own line + scatter vs sparse all-features (Lasso)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
sys_argv = sys.argv
import inks_norm as I   # reuses loaded data & helpers (prints its own table first)
m, X, E, ppm = I.m, I.X, I.E, I.ppm
LINES = {"S": 2.308, "Cl": 2.622, "K": 3.314, "Ca": 3.692, "Ti": 4.511, "Mn": 5.899, "Fe": 6.404,
         "Cu": 8.048, "Zn": 8.639, "Rb": 13.395, "Sr": 14.165, "Pb": 12.614}
F = {}
for exp in (1, 2, 3):
    sel = (m.exposure == exp).to_numpy(); xs = X[sel]; ids = m["sample"][sel].to_numpy()
    for el, c in LINES.items():
        F[f"{el}_b{exp}"] = pd.Series(I.net(xs, c), index=ids)
    if exp < 3:
        F[f"compton_b{exp}"] = pd.Series(I.roi(xs, 18.3, 19.4), index=ids)
        F[f"rayleigh_b{exp}"] = pd.Series(I.roi(xs, 19.9, 20.5), index=ids)
    else:
        F["scatter_b3"] = pd.Series(I.roi(xs, 10.0, 14.0), index=ids)
    F[f"live_b{exp}"] = pd.Series(m.livetime_s[sel].to_numpy(), index=ids)
F = pd.DataFrame(F)
L = np.log(F.clip(lower=1.0))
key = ppm.set_index("test_id")
out = []
for el in ["K", "Ca", "Ti", "Mn", "Fe", "Cu", "Zn", "Sr", "Pb"]:
    d = key[[el, "group"]].dropna().join(L, how="inner")
    d = d[d[el] > 0].dropna(); y = np.log(d[el].to_numpy()); g = d["group"].to_numpy()
    cv = GroupKFold(n_splits=len(set(g)))
    def r2(cols, model):
        p = cross_val_predict(model, d[cols].to_numpy(), y, groups=g, cv=cv)
        return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    own = [f"{el}_b{b}" for b in (1, 2, 3)]
    best_own = max(own, key=lambda c: r2([c], LinearRegression()))
    scat = [c for c in L.columns if c.startswith(("compton", "rayleigh", "scatter", "live"))]
    allc = list(L.columns)
    las = LassoCV(cv=5, alphas=40, max_iter=20000)
    r_all = r2(allc, las)
    las.fit(d[allc].to_numpy(), y)
    coef = pd.Series(las.coef_, index=allc); top = coef[coef.abs() > 0.05].sort_values(key=abs, ascending=False)
    out.append({"el": el, "n": len(d), "R2 own line": round(r2([best_own], LinearRegression()), 3), "beam": best_own[-2:],
                "R2 own+scatter": round(r2([best_own] + scat, LinearRegression()), 3), "R2 lasso all": round(r_all, 3),
                "top exponents": ", ".join(f"{k}:{v:+.2f}" for k, v in top.head(5).items())})
print("\n" + pd.DataFrame(out).to_string(index=False))
