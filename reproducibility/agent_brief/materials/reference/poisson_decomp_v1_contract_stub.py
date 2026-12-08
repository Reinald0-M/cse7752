"""MOCK for harness validation only: V1 prototype (Poisson EM + B-spline background + Fisher z>10), no nuisance."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.interpolate import BSpline
ROOT = Path(__file__).resolve().parents[1]

def _dict(E):
    std = pd.read_csv(ROOT / "data/txrf-bruker-standards/txrf_std_data.csv")
    names = std.iloc[:, 0].astype(str).tolist(); Es = np.array(std.columns[1:], float)
    T = np.clip(std.iloc[:, 1:].to_numpy(float), 0, None)
    T = np.array([np.interp(E, Es, t, left=0, right=0) for t in T])
    keep = T.sum(1) > 0; T = T[keep] / T[keep].sum(1, keepdims=True)
    return [n for n, k in zip(names, keep) if k], T

def _bs(E, n_knots=12, deg=3):
    t = np.r_[[E[0]] * deg, np.linspace(E[0], E[-1], n_knots), [E[-1]] * deg]; nb = len(t) - deg - 1
    return np.array([BSpline(t, np.eye(nb)[i], deg)(E) for i in range(nb)])

def decompose(counts, energy_keV, config=None):
    Y = np.asarray(counts, float); E = np.asarray(energy_keV, float)
    names, T = _dict(E); B = _bs(E); D = np.vstack([T, B]); K = len(names)
    A = np.ones((len(Y), len(D))) * Y.sum(1, keepdims=True) / D.sum(); cs = D.sum(1)
    for _ in range(3000): A *= ((Y / np.maximum(A @ D, 1e-12)) @ D.T) / cs
    lam = np.maximum(A @ D, 1e-12)
    dev = 2 * np.sum(np.where(Y > 0, Y * np.log(np.maximum(Y, 1e-12) / lam), 0) - (Y - lam), 1)
    se = np.full((len(Y), K), np.inf); dof = np.zeros(len(Y))
    for i in range(len(Y)):
        act = np.flatnonzero(A[i] > 1e-6 * A[i].max()); I = (D[act] / lam[i]) @ D[act].T
        s = np.sqrt(np.clip(np.diag(np.linalg.pinv(I)), 1e-30, None))
        for a, v in zip(act, s):
            if a < K: se[i, a] = v
        dof[i] = len(E) - len(act)
    coef = A[:, :K]; z = coef / se
    return {"elements": names, "coef": coef, "stderr": se, "present": z > 10, "deviance": dev, "dof": dof}
