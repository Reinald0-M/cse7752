"""Acceptance harness for the new Poisson decomposition (src/poisson_decomp.py).

Self-contained on purpose: it does NOT use the repo's synthetic generator or the new forward
model, so the method is never scored on data made by its own forward operator.

Scenarios (all on the Bruker standards grid, raw Poisson counts, smooth continuum background):
  S0 clean      templates exactly as in txrf_std_data.csv (inverse-crime reference)
  S1 fixed      +15 eV offset, +25 eV extra Gaussian sigma, 1% Si escape (same for every spectrum)
  S2 random     per spectrum: offset U(-25,25) eV, gain U(-0.3%,0.3%), extra sigma with Fano form
                (sigma at 6.4 keV U(0,35) eV), Si escape U(0,2%), low-energy exponential tail U(0,3%)
Real-data smoke tests: NIST 1643f / 1640a TXRF spectra (Ga internal standard must be detected; reduced
deviance and number of detected elements are reported, not enforced), TXRF train spectra (same, report only).
Reference run of the V1 prototype (no nuisance parameters): NIST deviance/dof 116-314, 45-48 elements detected.

Contract expected from src/poisson_decomp.py:
    decompose(counts: (n, n_bins) raw counts, energy_keV: (n_bins,), config: dict | None) -> dict with
      "elements": list[str] element symbols (element level, series aggregated)
      "coef":     (n, n_el) estimated net counts per element on the given grid
      "stderr":   (n, n_el)
      "present":  (n, n_el) bool
      "deviance": (n,)  Poisson deviance at the optimum
      "dof":      (n,)  n_bins - number of fitted parameters
      optional "nuisance": list[dict]

Usage:  python acceptance_eval.py --repo <repo root> [--n 200] [--only baseline|new|both] [--strict]
Exit code 1 if a hard threshold fails (S2 thresholds are enforced only with --strict).
Do not edit thresholds or scenario definitions; report disagreements instead.
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HARD = {"S0": {"F1": 0.90}, "S1": {"F1": 0.90, "FP_per_spectrum": 0.5}, "NIST": {"Ga_detect_rate": 0.95}}
STRICT = {"S2": {"F1": 0.85, "FP_per_spectrum": 1.0}}
EXCLUDE_FROM_GENERATION = {"Rh", "Ru"}  # their standards are dominated by a Cl Ka-like peak


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def energy_cols(df):
    out = []
    for c in df.columns:
        try: out.append((c, float(str(c).replace(" keV", ""))))
        except ValueError: pass
    return [c for c, _ in sorted(out, key=lambda t: t[1])], np.array(sorted(e for _, e in out))


# ---------------- forward perturbations (count conserving) ----------------
def rebin_affine(u, E, gain=0.0, offset=0.0):
    """Photon at true energy e is recorded at e*(1+gain)+offset."""
    w = E[1] - E[0]
    edges = np.r_[E - w / 2, E[-1] + w / 2]
    cum = np.r_[0.0, np.cumsum(u)]
    true_at_obs_edges = (edges - offset) / (1 + gain)
    return np.diff(np.interp(true_at_obs_edges, edges, cum))


def broaden(u, E, sigma_at):
    """Energy-dependent Gaussian broadening; sigma_at: (n_bins,) extra sigma in keV per source bin."""
    if np.all(sigma_at <= 0): return u
    s = np.maximum(sigma_at, 1e-6)
    K = np.exp(-0.5 * ((E[:, None] - E[None, :]) / s[None, :]) ** 2)
    K /= K.sum(0, keepdims=True)
    return K @ u


def si_escape(u, E, frac):
    if frac <= 0: return u
    src = np.where(E > 1.839, u, 0.0) * frac
    return u - src + rebin_affine(src, E, 0.0, -1.740)


def low_tail(u, E, frac, tau=0.06):
    if frac <= 0: return u
    w = E[1] - E[0]; n = int(6 * tau / w) + 1
    k = np.exp(-np.arange(n) * w / tau); k /= k.sum()
    tail = np.convolve(u[::-1], k)[: len(u)][::-1]  # moves counts toward lower energy
    return (1 - frac) * u + frac * tail


def continuum(E, rng):
    B = np.zeros_like(E)
    for a in rng.dirichlet(np.ones(4)):
        B += a * np.exp(-0.5 * ((E - rng.uniform(1, 14)) / rng.uniform(1.5, 4.0)) ** 2)
    return B / B.max()


def make_scenario(name, T, names, E, n, seed):
    rng = np.random.default_rng(seed)
    si = names.index("Si"); pool = [i for i in range(len(names)) if i != si]
    Y, Ftrue, P = [], [], []
    for _ in range(n):
        k = int(rng.integers(2, 9)); sel = np.r_[si, rng.choice(pool, k - 1, replace=False)]
        f = np.zeros(len(names)); f[sel] = rng.dirichlet(np.ones(k))
        total = float(np.exp(rng.uniform(np.log(1e4), np.log(5e7))))
        u = total * (f @ T)
        if name == "S1":
            p = dict(offset=0.015, gain=0.0, s64=0.025, esc=0.01, tail=0.0)
        elif name == "S2":
            p = dict(offset=rng.uniform(-0.025, 0.025), gain=rng.uniform(-0.003, 0.003),
                     s64=rng.uniform(0, 0.035), esc=rng.uniform(0, 0.02), tail=rng.uniform(0, 0.03))
        else:
            p = dict(offset=0.0, gain=0.0, s64=0.0, esc=0.0, tail=0.0)
        if p["s64"] > 0:  # Fano form: sigma^2 = a + b E, split 50/50 at 6.4 keV
            a = 0.5 * p["s64"] ** 2; b = 0.5 * p["s64"] ** 2 / 6.4
            u = broaden(u, E, np.sqrt(a + b * np.clip(E, 0, None)))
        u = low_tail(u, E, p["tail"]); u = si_escape(u, E, p["esc"])
        u = rebin_affine(u, E, p["gain"], p["offset"])
        lam = np.clip(u, 0, None) + continuum(E, rng) * u.max() * rng.uniform(0.005, 0.05)
        Y.append(rng.poisson(lam)); Ftrue.append(f * total); P.append(p)
    return np.array(Y, float), np.array(Ftrue), P


# ---------------- methods ----------------
def run_baseline(repo, Y, E, std):
    sd = load_module(repo / "src" / "signal-decomp.py", "signal_decomp_b0")
    cols, _ = energy_cols(std)
    df = pd.DataFrame(Y, columns=cols); df.insert(0, "sample", [str(i) for i in range(len(Y))])
    proc = sd.process_samples(df)
    _, elements, _, W, _, _ = sd.regression_fit(proc, std, alpha=1e-6)
    present = W >= W.max(1, keepdims=True) * 0.1
    return {"elements": list(elements), "present": present, "coef": None}


def run_new(repo, Y, E):
    pd_mod = load_module(repo / "src" / "poisson_decomp.py", "poisson_decomp_new")
    t0 = time.time(); out = pd_mod.decompose(Y, E, None); out["_runtime_s"] = time.time() - t0
    for k in ("elements", "coef", "stderr", "present", "deviance", "dof"):
        if k not in out: raise KeyError(f"decompose() output is missing '{k}'")
    out["present"] = np.asarray(out["present"], bool)
    return out


# ---------------- scoring ----------------
def score(out, names, Ftrue):
    idx = {e: i for i, e in enumerate(out["elements"])}
    det = np.zeros(Ftrue.shape, bool); est = np.full(Ftrue.shape, np.nan)
    for j, e in enumerate(names):
        if e in idx:
            det[:, j] = out["present"][:, idx[e]]
            if out.get("coef") is not None: est[:, j] = np.asarray(out["coef"])[:, idx[e]]
    # false positives on elements the method reports but the generator never uses (e.g. Rh, Ru)
    extra_fp = sum(int(np.asarray(out["present"])[:, i].sum()) for e, i in idx.items() if e not in names and e != "Si")
    truth = Ftrue > 0; m = np.array([e != "Si" for e in names])
    tp = (det & truth)[:, m].sum(); fp = (det & ~truth)[:, m].sum() + extra_fp; fn = (~det & truth)[:, m].sum()
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    share = Ftrue / Ftrue.sum(1, keepdims=True)
    res = {"precision": P, "recall": R, "F1": 2 * P * R / max(P + R, 1e-12), "FP_per_spectrum": fp / len(Ftrue)}
    for lo, hi, lab in [(0, .02, "recall_trace<2%"), (.02, .1, "recall_minor2-10%"), (.1, 1.01, "recall_major>10%")]:
        b = truth & (share >= lo) & (share < hi); b[:, ~m] = False
        res[lab] = (det & b).sum() / max(b.sum(), 1)
    ok = truth & (share >= .02) & np.isfinite(est) & (est > 0); ok[:, ~m] = False
    res["coef_median_abs_log_err(share>=2%)"] = float(np.median(np.abs(np.log(est[ok] / Ftrue[ok])))) if ok.any() else None
    fpel = pd.Series((det & ~truth)[:, m].sum(0), index=np.array(names)[m]).sort_values(ascending=False)
    res["top_false_positives"] = {k: int(v) for k, v in fpel.head(5).items() if v > 0}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026); ap.add_argument("--only", default="both", choices=["baseline", "new", "both"])
    ap.add_argument("--strict", action="store_true"); ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(); repo = a.repo.resolve()
    std = pd.read_csv(repo / "data/txrf-bruker-standards/txrf_std_data.csv")
    std = std.rename(columns={std.columns[0]: "element"})
    cols, E = energy_cols(std)
    T_all = np.clip(std[cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float), 0, None)
    names_all = std["element"].astype(str).tolist()
    keep = [i for i, e in enumerate(names_all) if e not in EXCLUDE_FROM_GENERATION and T_all[i].sum() > 0]
    T = T_all[keep] / T_all[keep].sum(1, keepdims=True); names = [names_all[i] for i in keep]

    report, failures = {}, []
    for sc in ("S0", "S1", "S2"):
        Y, Ft, _ = make_scenario(sc, T, names, E, a.n, a.seed + {"S0": 0, "S1": 1, "S2": 2}[sc])
        report[sc] = {}
        if a.only in ("baseline", "both"): report[sc]["B0_repo"] = score(run_baseline(repo, Y, E, std), names, Ft)
        if a.only in ("new", "both"):
            out = run_new(repo, Y, E); r = score(out, names, Ft)
            r["runtime_s"] = round(out["_runtime_s"], 1)
            r["median_deviance_per_dof"] = float(np.median(np.asarray(out["deviance"]) / np.asarray(out["dof"])))
            report[sc]["NEW"] = r
            for k, thr in {**HARD.get(sc, {}), **(STRICT.get(sc, {}) if a.strict else {})}.items():
                v = r[k]; bad = v > thr if k == "FP_per_spectrum" else v < thr
                if bad: failures.append(f"{sc} {k}={v:.3f} (threshold {thr})")

    if a.only in ("new", "both"):
        rw = repo / "data/txrf-real-world"; report["NIST"] = {}
        for f in ("nist-1643f-restr.csv", "nist-1640a-restr.csv"):
            d = pd.read_csv(rw / f); c, En = energy_cols(d)
            out = run_new(repo, d[c].to_numpy(float), En)
            els = list(out["elements"]); ga = out["present"][:, els.index("Ga")].mean() if "Ga" in els else 0.0
            report["NIST"][f] = {"n": len(d), "Ga_detect_rate": float(ga),
                                 "median_deviance_per_dof": float(np.median(np.asarray(out["deviance"]) / np.asarray(out["dof"]))),
                                 "median_n_detected_per_spectrum": float(np.median(out["present"].sum(1))),
                                 "detected_any": sorted({e for i, e in enumerate(els) if out["present"][:, i].any()})}
            if ga < HARD["NIST"]["Ga_detect_rate"]: failures.append(f"NIST {f} Ga_detect_rate={ga:.2f}")
        d = pd.read_csv(rw / "train_raw.csv"); c, Et = energy_cols(d)
        out = run_new(repo, d[c].to_numpy(float), Et)
        report["TXRF_train"] = {"n": len(d), "runtime_s": round(out["_runtime_s"], 1),
                                "median_n_detected_per_spectrum": float(np.median(out["present"].sum(1))),
                                "median_deviance_per_dof": float(np.median(np.asarray(out["deviance"]) / np.asarray(out["dof"])))}

    out_dir = a.out or repo / "outputs" / "acceptance"; out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "acceptance_report.json").write_text(json.dumps(report, indent=2, default=float))
    rows = [{"scenario": sc, "method": m, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "top_false_positives"}}
            for sc in ("S0", "S1", "S2") for m, r in report[sc].items()]
    table = pd.DataFrame(rows).to_string(index=False); print(table)
    if "NIST" in report:
        for f, v in report["NIST"].items():
            print(f, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in v.items() if k != "detected_any"})
        print("TXRF_train:", {k: (round(x, 2) if isinstance(x, float) else x) for k, x in report["TXRF_train"].items()})
    print("\nFAILURES:" if failures else "\nAll enforced thresholds passed.", *failures, sep="\n  ")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
