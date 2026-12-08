"""Compare current pipeline (asls + ridge + 10%-of-max rule) with a Poisson forward-model fit
on synthetic spectra: (a) clean = same templates as the fit (inverse crime),
(b) perturbed = energy shift + extra broadening + Si escape, unknown to the fit."""
import sys, glob, importlib.util, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import BSpline

R = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
spec = importlib.util.spec_from_file_location("sd", f"{R}/src/signal-decomp.py")
sd = importlib.util.module_from_spec(spec); spec.loader.exec_module(sd)

std = sd.load_stds(f"{R}/data/txrf-bruker-standards/txrf_std_data.csv")
cols = [c for c, _ in sd.energy_columns(std)]
E = np.array([float(c) for c in cols]); els = std["element"].astype(str).to_numpy()
T = np.clip(std[cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float), 0, None)
T /= T.sum(1, keepdims=True)
K = len(els); dE = E[1] - E[0]

def perturb(T, shift_keV=0.015, extra_sigma_keV=0.025, esc=0.01):
    out = []
    for t in T:
        u = np.interp(E - shift_keV, E, t, left=0, right=0)
        u = gaussian_filter1d(u, extra_sigma_keV / dE)
        u = u + esc * np.interp(E + 1.74, E, u, left=0, right=0)  # Si escape peak
        out.append(u / max(u.sum(), 1e-12))
    return np.array(out)

def baseline_curve(rng, n):
    x = np.linspace(-1, 1, n); s = 1 + rng.uniform(-.5, .5) * x + rng.uniform(-.5, 1.) * x**2
    s -= s.min(); return s / max(s.max(), 1e-12)

def make(Tgen, n, seed):
    rng = np.random.default_rng(seed); si = list(els).index("Si"); others = np.delete(np.arange(K), si)
    Y, F = [], []
    for _ in range(n):
        k = int(rng.integers(2, 9)); sel = np.r_[si, rng.choice(others, k - 1, replace=False)]
        f = np.zeros(K); f[sel] = rng.dirichlet(np.ones(k))
        total = np.exp(rng.uniform(np.log(1.2e4), np.log(4.6e7)))
        lam = total * (f @ Tgen); lam = lam + baseline_curve(rng, len(E)) * lam.max() * rng.uniform(0, .05)
        Y.append(rng.poisson(lam)); F.append(f)
    return np.array(Y, float), np.array(F)

# ---------- B0: the repo's current method, called through its own functions
def current_method(Y):
    df = pd.DataFrame(Y, columns=cols); df.insert(0, "sample", [str(i) for i in range(len(Y))])
    proc = sd.process_samples(df)
    _, _, _, W, _, _ = sd.regression_fit(proc, std, alpha=1e-6)
    det = W >= W.max(1, keepdims=True) * 0.1
    return det

# ---------- V1: Poisson likelihood, joint nonnegative B-spline background, Fisher z-test
def bspline_basis(n_knots=12, deg=3):
    t = np.r_[[E[0]] * deg, np.linspace(E[0], E[-1], n_knots), [E[-1]] * deg]
    nb = len(t) - deg - 1
    return np.array([BSpline(t, np.eye(nb)[i], deg)(E) for i in range(nb)])

B = bspline_basis()
def poisson_fit(Y, D, iters=3000):
    A = np.full((len(Y), len(D)), 1.0) * Y.sum(1, keepdims=True) / D.sum()
    cs = D.sum(1)
    for _ in range(iters):  # EM / multiplicative updates for Poisson NNLS
        A *= ((Y / np.maximum(A @ D, 1e-12)) @ D.T) / cs
    return A

def poisson_method(Y, D_el, z_thr=5.0):
    D = np.vstack([D_el, B]); A = poisson_fit(Y, D)
    det = np.zeros((len(Y), len(D_el)), bool); Z = np.zeros_like(det, float)
    for i in range(len(Y)):
        lam = np.maximum(A[i] @ D, 1e-9)
        act = np.flatnonzero(A[i] > 1e-6 * A[i].max())
        I = (D[act] / lam) @ D[act].T
        se = np.sqrt(np.clip(np.diag(np.linalg.pinv(I)), 1e-30, None))
        z = A[i, act] / se
        for a, zz in zip(act, z):
            if a < len(D_el): Z[i, a] = zz; det[i, a] = zz > z_thr
    return det

def report(name, det, F):
    truth = F > 0; m = np.ones(K, bool); m[list(els).index("Si")] = False
    tp = (det & truth)[:, m].sum(); fp = (det & ~truth)[:, m].sum(); fn = (~det & truth)[:, m].sum()
    P, Rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    inr = T.sum(1)  # area on fit grid (==1); effective count share of each element:
    share = F / F.sum(1, keepdims=True)
    rec = {}
    for lo, hi, lab in [(0, .02, "trace<2%"), (.02, .1, "minor2-10%"), (.1, 1.01, "major>10%")]:
        b = truth & (share >= lo) & (share < hi); b[:, ~m] = False
        rec[lab] = (det & b).sum() / max(b.sum(), 1)
    print(f"{name:<32} P={P:.3f} R={Rc:.3f} F1={2*P*Rc/max(P+Rc,1e-9):.3f} FP/spectrum={fp/len(F):.2f} "
          + " ".join(f"R[{k}]={v:.2f}" for k, v in rec.items()))
    fpel = pd.Series((det & ~truth)[:, m].sum(0), index=els[m]).sort_values(ascending=False)
    print("    top false positives:", fpel.head(6).to_dict())

if __name__ == "__main__":
    for tag, Tgen in [("clean (inverse crime)", T), ("perturbed (+15 eV, +25 eV sigma, escape)", perturb(T))]:
        Y, F = make(Tgen, N, seed=7)
        print(f"\n=== synthetic {tag}, n={N}")
        report("B0 repo: asls+ridge+10%max", current_method(Y), F)
        for z in (5.0, 10.0):
            report(f"V1 Poisson+bg spline, z>{z:g}", poisson_method(Y, T, z), F)
