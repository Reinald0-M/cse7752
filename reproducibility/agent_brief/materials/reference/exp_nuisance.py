"""V3: same Poisson model, plus per-spectrum physical nuisance parameters
(energy offset, extra Gaussian width, Si-escape fraction) chosen by deviance on a small grid."""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
sys.argv = sys.argv[:3]
import exp_detect as X

def deviance(Y, Lam):
    Lam = np.maximum(Lam, 1e-12)
    return 2 * np.sum(np.where(Y > 0, Y * np.log(np.maximum(Y, 1e-12) / Lam), 0) - (Y - Lam), axis=1)

def fit_nuisance(Y, shifts=(0, .005, .01, .015, .02, .025), sigmas=(0, .015, .025, .035), escs=(0, .01, .02)):
    best_dev = np.full(len(Y), np.inf); best = [None] * len(Y)
    for s in shifts:
        for g in sigmas:
            for e in escs:
                Te = X.perturb(X.T, s, g, e) if (s or g or e) else X.T
                D = np.vstack([Te, X.B]); A = X.poisson_fit(Y, D, iters=800)
                dev = deviance(Y, A @ D)
                for i in np.flatnonzero(dev < best_dev):
                    best_dev[i] = dev[i]; best[i] = (s, g, e)
    return best

if __name__ == "__main__":
    import collections
    Y, F = X.make(X.perturb(X.T), X.N, seed=7)
    params = fit_nuisance(Y)
    print("chosen (shift, sigma, escape) counts:", collections.Counter(params).most_common(4))
    det = np.zeros((len(Y), X.K), bool)
    for p in set(params):
        idx = [i for i, q in enumerate(params) if q == p]
        for z in (10.0,):
            det[idx] = X.poisson_method(Y[idx], X.perturb(X.T, *p) if any(p) else X.T, z)
    X.report("V3 Poisson+bg+nuisance, z>10", det, F)
