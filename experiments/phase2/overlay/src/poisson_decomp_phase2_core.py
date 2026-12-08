"""Phase 2 native-grid, series-dictionary count-domain inverse solver.

This is a new implementation, not the unavailable historical Phase 1/2 code.
It fits raw counts with nonnegative elemental and background amplitudes and
bounded detector-response parameters. Public coefficients are retained-window
net counts. The independent acceptance harness is intentionally not imported.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import minimize, nnls
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent

DEFAULT_CONFIG = {"dictionary_path": str(ROOT/"data/txrf-bruker-standards/txrf_std_dict_v2.csv"),
                  "background_knots": 36, "fit_nuisance": True, "max_iter": 400,
                  "detection_threshold": None, "workers": 4, "elements": None,
                  "min_observable_area": .05, "cluster_elimination": True,
                  "max_cluster_checks": 12, "return_fitted": False,
                  "calibration_path": None, "lbfgs_memory": 100,
                  "source_probability_tolerance": 1e-12}


def _effective_config(config=None):
    cfg = dict(DEFAULT_CONFIG)
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError("config must be a dict or None")
        unknown = set(config)-set(cfg)
        if unknown:
            raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
        cfg.update(config)
    for key in ("dictionary_path", "calibration_path"):
        if cfg[key] is not None:
            if not isinstance(cfg[key], (str, Path)) or not str(cfg[key]).strip():
                raise ValueError(f"{key} must be a nonempty path")
            p = Path(cfg[key]).expanduser()
            cfg[key] = str(p if p.is_absolute() else ROOT / p)
    return cfg


def load_configuration(path):
    """Load JSON or safe YAML, accepting a dataset's explicit solver mapping.

    Top-level metadata is accepted only when a ``solver`` child is present;
    it is never passed through as arbitrary solver options.  Relative solver
    dictionary/certificate paths are rooted at this repository, not the shell's
    current directory.  Unknown solver keys are rejected by the core schema.
    """
    path = Path(path)
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml
        payload = yaml.safe_load(path.read_text())
    else:
        payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("configuration file must contain a mapping")
    config = payload["solver"] if "solver" in payload else payload
    if not isinstance(config, dict):
        raise ValueError("solver configuration must be a mapping")
    return _effective_config(config)


def configuration_fingerprint(config=None):
    cfg = _effective_config(config)
    excluded = {"dictionary_path", "workers", "return_fitted", "detection_threshold", "calibration_path"}
    pipeline = {key: value for key, value in cfg.items() if key not in excluded}
    canonical = json.dumps(pipeline, sort_keys=True, separators=(",", ":"))
    return pipeline, hashlib.sha256(canonical.encode()).hexdigest()


def _forward():
    # The referee loads this file by absolute path without adding src to sys.path.
    path = SRC / "forward_model_phase2.py"
    name = "_cse7752_rebuilt_forward_phase2_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _energy_columns(frame):
    pairs = []
    for col in frame.columns:
        try:
            pairs.append((float(str(col).replace(" keV", "")), col))
        except ValueError:
            continue
    pairs.sort()
    return np.array([x[0] for x in pairs]), [x[1] for x in pairs]


def _validate(counts, energy):
    y = np.asarray(counts, dtype=float)
    e = np.asarray(energy, dtype=float)
    if y.ndim != 2 or e.ndim != 1 or len(e) < 2 or y.shape[1] != len(e):
        raise ValueError("counts must have shape (n, n_bins), energy_keV (n_bins,)")
    if not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("counts must be finite, nonnegative raw channel counts")
    if not np.isfinite(e).all() or np.any(np.diff(e) <= 0):
        raise ValueError("energy_keV must be finite and strictly increasing")
    if not np.allclose(np.diff(e), np.diff(e)[0], rtol=1e-6, atol=1e-10):
        raise ValueError("energy_keV must be uniformly spaced")
    return y, e


def _background(e, n_knots):
    if int(n_knots) < 2:
        raise ValueError("background_knots must be at least 2")
    knots = np.r_[[e[0]] * 3, np.linspace(e[0], e[-1], int(n_knots)), [e[-1]] * 3]
    b = BSpline.design_matrix(e, knots, 3).toarray().T
    b /= np.maximum(b.sum(axis=1, keepdims=True), 1e-300)
    return b


class _Basis:
    pass


@lru_cache(maxsize=16)
def _basis(path, mtime, grid, n_knots, subset, min_area, source_probability_tolerance=None):
    e = np.array(grid)
    frame = pd.read_csv(path)
    src_e, cols = _energy_columns(frame)
    if len(cols) < 2:
        raise ValueError("dictionary has no uniform spectral energy columns")
    raw = frame[cols].apply(pd.to_numeric, errors="raise").to_numpy(float)
    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("dictionary counts must be finite and nonnegative")
    atom_names = frame["atom"].astype(str).tolist() if "atom" in frame else frame.iloc[:, 0].astype(str).tolist()
    element_names = frame["element"].astype(str).tolist() if "element" in frame else frame.iloc[:, 0].astype(str).tolist()
    area = raw.sum(axis=1)
    unit = raw / np.maximum(area[:, None], 1e-300)
    rebinned = _forward().resample(unit, src_e, e)
    retained = rebinned.sum(axis=1)
    keep = (area > 0) & (retained > 1e-12) & (retained >= float(min_area))
    if subset:
        missing = set(subset) - set(element_names)
        if missing:
            raise ValueError(f"requested elements missing from dictionary: {sorted(missing)}")
        keep &= np.isin(element_names, subset)
    if not keep.any():
        raise ValueError("no observable dictionary atoms on requested energy grid")
    support, support_record = _forward().bounded_source_support(src_e, e, source_probability_tolerance)
    q = _Basis()
    q.e = e
    q.full_source_e = src_e
    q.source_e = src_e[support]
    # Full-native normalisation above is retained: never divide by cropped area.
    q.d = unit[keep, support]
    q.source_support = support_record
    q.source_discarded_mass = (unit[keep,:support.start].sum(1)
                               + unit[keep,support.stop:].sum(1))
    # Screening and initialisation use the complete-source zero-response view.
    # Actual responses use either full native support or its explicitly bounded
    # subset, retaining the complete-source normalisation in either case.
    q.identity_observed = rebinned[keep]
    q.atom_names = [s for s, k in zip(atom_names, keep) if k]
    q.atom_elements = [s for s, k in zip(element_names, keep) if k]
    q.elements = list(dict.fromkeys(q.atom_elements))
    q.group = np.array([q.elements.index(s) for s in q.atom_elements])
    q.b = _background(e, n_knots)
    q.k = len(q.d)
    q.nb = len(q.b)
    norm = np.linalg.norm(q.identity_observed, axis=1)
    coherence = (q.identity_observed @ q.identity_observed.T) / np.maximum(norm[:, None] * norm[None, :], 1e-300)
    np.fill_diagonal(coherence, 0)
    _, q.clusters = connected_components(coherence > .8, directed=False)
    q.objective = None
    q.information_derivatives = None
    q.excluded = [{"atom": a, "element": el, "retained_fraction": float(r),
                   "reason": "outside configured elements" if subset and el not in subset else "insufficient observable area"}
                  for a, el, r, k in zip(atom_names, element_names, retained, keep) if not k]
    return q


def _unpack(theta):
    off, gain, variance, a_fraction, escape, tail = theta
    s2 = .06 ** 2 * variance
    return {"offset_keV": .05 * off, "gain": .01 * gain,
            "a": s2 * a_fraction, "b": s2 * (1 - a_fraction) / 6.4,
            "escape_frac": .05 * escape, "tail_frac": .1 * tail,
            "tau_keV": .06}


def _response(basis, counts, theta):
    return _forward().apply_response_to_grid(counts, basis.source_e, basis.e, **_unpack(theta))


def _make_objective(basis):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    d = jnp.asarray(basis.d)
    b = jnp.asarray(basis.b)
    k, nb = basis.k, basis.nb
    response_to_grid = _forward().make_jax_response_to_grid(basis.source_e, basis.e)
    def objective(params, y):
        t = params[k + nb:]
        s2 = .06 ** 2 * t[2]
        u = params[:k] @ d
        response = response_to_grid(
            u, offset_keV=.05*t[0], gain=.01*t[1],
            a=s2*t[3], b=s2*(1-t[3])/6.4,
            escape_frac=.05*t[4], tail_frac=.1*t[5], tau_keV=.06)
        mu = jnp.maximum(response + params[k:k+nb] @ b, 1e-15)
        return jnp.sum(mu - y * jnp.log(mu))
    return jax.jit(jax.value_and_grad(objective))


def _make_information_derivatives(basis):
    import jax
    import jax.numpy as jnp
    response = _forward().make_jax_response_to_grid(basis.source_e, basis.e)
    survival = _forward().make_jax_survival_to_grid(basis.source_e, basis.e)
    def kwargs(t):
        s2 = .06**2*t[2]
        return dict(offset_keV=.05*t[0], gain=.01*t[1], a=s2*t[3],
                    b=s2*(1-t[3])/6.4, escape_frac=.05*t[4], tail_frac=.1*t[5], tau_keV=.06)
    def mixed(t, u):
        return response(u, **kwargs(t))
    def retained(t):
        return survival(**kwargs(t))
    # Forward mode has only six tangent directions, regardless of atom count.
    return jax.jit(jax.jacfwd(mixed, argnums=0)), jax.jit(jax.jacfwd(retained))


def _linear_fit(y, design, initial=None, maxiter=300):
    """Scaled convex Poisson fit. Amplitudes are fractions of raw total counts."""
    total = max(float(y.sum()), 1.0)
    v = y / total
    if initial is None:
        w = 1 / np.sqrt(np.maximum(v, 1 / total))
        try:
            initial = nnls(design.T * w[:, None], v * w, maxiter=20*len(design))[0]
        except (RuntimeError, ValueError):
            initial = np.full(len(design), 1 / max(design.sum(), 1))
    initial = np.maximum(np.asarray(initial, float), 0)
    def fun(a):
        mu = np.maximum(a @ design, 1e-15)
        return float(np.sum(mu - v*np.log(mu))), design @ (1 - v/mu)
    result = minimize(fun, initial, jac=True, bounds=[(0, None)]*len(design),
                      method="L-BFGS-B", options={"maxiter": int(maxiter), "ftol": 1e-13,
                                                "gtol": 1e-8, "maxls": 40})
    return np.maximum(result.x, 0), result


def _deviance(y, mu):
    mu = np.maximum(mu, 1e-12)
    terms = np.array(mu - y)
    positive = y > 0
    terms[positive] += y[positive] * np.log(y[positive] / mu[positive])
    return max(float(2 * terms.sum()), 0.0)


def poisson_stderr_floor(coef, stderr, phi):
    """Safeguard the regular Fisher count-functional information bound.

    Scaling a nonnegative elemental mean component implies Fisher/delta
    variance >= its retained count in this unconstrained mixture model.
    Numerical active-set truncation must not turn a tiny positive amplitude
    into nearly zero uncertainty through nuisance derivatives alone. This is
    not a sampling-variance or coverage theorem for biased, boundary or
    support-selected estimators; independent null validation is still needed.
    """
    c, s, p = np.asarray(coef, float), np.asarray(stderr, float), np.asarray(phi, float)
    if np.any(~np.isfinite(c)) or np.any(c < 0) or np.any(np.isnan(s)) or np.any(s < 0):
        raise ValueError("invalid coefficient or standard error for Poisson information guard")
    if np.any(~np.isfinite(p)) or np.any(p < 1):
        raise ValueError("quasi-Poisson inflation must be finite and at least one")
    if c.ndim == 2 and p.ndim == 1:
        p = p[:, None]
    return np.maximum(s, np.sqrt(p*c))


def _fisher(y, basis, amplitudes, theta, transformed, fit_nuisance):
    """Joint information and delta-method covariance for retained element sums."""
    k = basis.k
    design = np.vstack([transformed, basis.b])
    a = np.asarray(amplitudes)
    mu = np.maximum(a @ design, 1e-10)
    active = np.flatnonzero(a > max(float(a.max())*1e-9, 1e-8))
    jac = list(design[active])
    n_nuisance = 6 if fit_nuisance else 0
    retention = transformed.sum(axis=1)
    retention_grad = np.zeros((k, n_nuisance))
    if fit_nuisance:
        mix = a[:k] @ basis.d
        mean_jacobian, survival_jacobian = basis.information_derivatives
        dj = np.asarray(mean_jacobian(theta, mix))
        jac.extend(dj.T)
        retention_grad = basis.d @ np.asarray(survival_jacobian(theta))
    jmat = np.asarray(jac)
    dof = max(len(y) - len(active) - n_nuisance, 1)
    dev = _deviance(y, mu)
    phi = max(1.0, dev/dof)
    weighted = jmat / np.sqrt(mu)
    norm = np.linalg.norm(weighted, axis=1)
    safe_norm = np.maximum(norm, 1e-150)
    normalized = weighted / safe_norm[:, None]
    info = normalized @ normalized.T
    eig, vec = np.linalg.eigh(info)
    good = eig > max(float(eig.max(initial=0))*1e-10, 1e-12)
    inverse = (vec[:, good] / eig[good]) @ vec[:, good].T if good.any() else np.zeros_like(info)
    covariance = inverse / safe_norm[:, None] / safe_norm[None, :] * phi
    atom_se = np.full(k, np.inf)
    gradients = np.zeros((len(basis.elements), len(jmat)))
    for j, ai in enumerate(active):
        if ai < k:
            gradients[basis.group[ai], j] += retention[ai]
            atom_se[ai] = np.sqrt(max(covariance[j, j], 0))*retention[ai]
    if fit_nuisance:
        for ai in range(k):
            gradients[basis.group[ai], len(active):] += a[ai]*retention_grad[ai]
    variance = np.einsum('ij,jk,ik->i', gradients, covariance, gradients)
    se = np.sqrt(np.maximum(variance, 0))
    if (~good).any():
        null = vec[:, ~good]
        # Null-space projections invalidate a reported direction instead of
        # spuriously making its variance zero through a pseudoinverse.
        projection = (gradients/safe_norm[None, :]) @ null
        full_norm = np.linalg.norm(gradients/safe_norm[None, :], axis=1)
        singular = np.linalg.norm(projection, axis=1) > np.maximum(full_norm*1e-6, 1e-20)
        se[singular] = np.inf
    coef = np.bincount(basis.group, weights=a[:k]*retention, minlength=len(basis.elements))
    se = poisson_stderr_floor(coef, se, phi)
    se[(coef <= 0) | (se <= 0)] = np.inf
    return coef, se, atom_se, dev, dof, phi, int((~good).sum()), mu


def _fit_one(y, basis, cfg, threshold):
    k, nb = basis.k, basis.nb
    total = float(y.sum())
    if total <= 0:
        m = len(basis.elements)
        return {"coef": np.zeros(m), "stderr": np.full(m, np.inf),
                "present": np.zeros(m, bool), "deviance": 0., "dof": len(y),
                "nuisance": {**_unpack(np.zeros(6)), "sigma64_keV": 0., "converged": True,
                             "optimizer_message": "zero-count spectrum", "phi": 1.},
                "fitted": np.zeros_like(y)}
    fit_nuisance = bool(cfg["fit_nuisance"])
    theta = np.array([0., 0., .08, .5, .1, .05]) if fit_nuisance else np.zeros(6)
    transformed = _response(basis, basis.d, theta) if fit_nuisance else basis.identity_observed
    design = np.vstack([transformed, basis.b])
    amplitudes, linear = _linear_fit(y, design, maxiter=min(int(cfg["max_iter"]), 200))
    result = linear
    projected_gradient = None
    if fit_nuisance:
        initial = np.r_[amplitudes, theta]
        bounds = [(0, None)]*(k+nb) + [(-1, 1), (-1, 1), (0, 1), (0, 1), (0, 1), (0, 1)]
        def fun(params):
            val, grad = basis.objective(params, y/total)
            return float(val), np.asarray(grad, float)
        result = minimize(fun, initial, jac=True, bounds=bounds, method="L-BFGS-B",
                          options={"maxiter": int(cfg["max_iter"]), "ftol": 1e-12,
                                   "gtol": 2e-7, "maxls": 40, "maxcor": int(cfg["lbfgs_memory"])})
        amplitudes = np.maximum(result.x[:k+nb], 0)
        theta = result.x[k+nb:]
        transformed = _response(basis, basis.d, theta)
        design = np.vstack([transformed, basis.b])
        # Remove residual coefficient error after a non-linear stopping event.
        amplitudes, linear = _linear_fit(y, design, amplitudes, maxiter=200)
        final_params = np.r_[amplitudes, theta]
        _, final_gradient = fun(final_params)
        projected = final_gradient.copy()
        for j, (lo, hi) in enumerate(bounds):
            if lo is not None and final_params[j] <= lo+1e-10 and projected[j] > 0:
                projected[j] = 0
            if hi is not None and final_params[j] >= hi-1e-10 and projected[j] < 0:
                projected[j] = 0
        projected_gradient = float(np.max(np.abs(projected)))
    physical = amplitudes*total
    fit = _fisher(y, basis, physical, theta, transformed, fit_nuisance)
    coef, se, atom_se, dev, dof, phi, nullity, mu = fit
    bic_removed = []
    if cfg["cluster_elimination"]:
        active_atoms = physical[:k] > max(float(physical[:k].max())*1e-7, 1e-6)
        candidates = []
        for cluster in np.unique(basis.clusters):
            members = np.flatnonzero((basis.clusters == cluster) & active_atoms)
            if len(members) > 1:
                candidates.extend(members.tolist())
        candidates.sort(key=lambda i: physical[i]/max(atom_se[i], 1e-100))
        eliminated = np.zeros(k+nb, dtype=bool)
        for ai in candidates[:int(cfg["max_cluster_checks"])]:
            if physical[ai] <= 0:
                continue
            # Strong independent evidence cannot improve BIC when removed.
            score = physical[ai]*transformed[ai].sum()/max(atom_se[ai], 1e-100)
            if score > 2*np.sqrt(np.log(len(y))):
                continue
            keep = ~eliminated.copy(); keep[ai] = False
            trial, trial_result = _linear_fit(y, design[keep], physical[keep]/total,
                                              maxiter=120)
            trial_physical = np.zeros(k+nb); trial_physical[keep] = trial*total
            trial_dev = _deviance(y, trial_physical @ design)
            if trial_dev-dev < np.log(len(y)):
                physical = trial_physical
                dev = trial_dev
                bic_removed.append(basis.atom_names[ai])
                eliminated[ai] = True
        if bic_removed:
            fit = _fisher(y, basis, physical, theta, transformed, fit_nuisance)
            coef, se, atom_se, dev, dof, phi, nullity, mu = fit
    z = np.divide(coef, se, out=np.zeros_like(coef), where=np.isfinite(se) & (se > 0))
    nuisance = {k: float(v) for k, v in _unpack(theta).items()}
    nuisance.update({"sigma64_keV": float(np.sqrt(nuisance["a"]+6.4*nuisance["b"])),
                     "converged": bool(result.success and linear.success),
                     "optimizer_message": str(result.message),
                     "linear_optimizer_message": str(linear.message),
                     "n_iterations": int(result.nit), "projected_gradient_inf": projected_gradient,
                     "phi": float(phi), "fisher_nullity": nullity,
                     "bic_removed_atoms": bic_removed,
                     "pre_response_element_counts": np.bincount(basis.group, weights=physical[:k], minlength=len(basis.elements)).tolist(),
                     "retained_element_counts": coef.tolist(),
                     "zero_response_outside_window_counts": float(np.sum(physical[:k]*(1-basis.identity_observed.sum(1)))),
                     "response_incremental_lost_counts": float(np.sum(physical[:k]*(basis.identity_observed.sum(1)-transformed.sum(1)))),
                     "response_incremental_loss_note": "Signed change relative to zero response; negative means native photons move into the observed window.",
                     "window_lost_counts": float(np.sum(physical[:k]*(1-transformed.sum(1)))),
                     "discarded_source_input_counts": float(physical[:k]@basis.source_discarded_mass),
                     "source_transport_L1_count_bound": float(physical[:k].sum()*basis.source_support["mathematical_output_L1_bound_per_input_photon"]),
                     "source_transport_bound_note": "Plug-in fixed-amplitude, fixed-response expected transport bound only; not a bound on the difference between separately optimised fits.",
                     "conditional_support_uncertainty": True})
    return {"coef": coef, "stderr": se, "present": z > threshold,
            "deviance": dev, "dof": dof, "nuisance": nuisance, "fitted": mu}


def decompose(counts, energy_keV, config=None):
    """Fit a batch; coefficients and uncertainties are retained-window counts."""
    cfg = _effective_config(config)
    y, e = _validate(counts, energy_keV)
    if int(cfg["workers"]) < 1 or int(cfg["max_iter"]) < 1 or int(cfg["lbfgs_memory"]) < 1:
        raise ValueError("workers, max_iter and lbfgs_memory must be positive")
    path = Path(cfg["dictionary_path"]).resolve()
    basis = _basis(str(path), path.stat().st_mtime_ns, tuple(e), int(cfg["background_knots"]),
                   tuple(cfg["elements"] or []), float(cfg["min_observable_area"]),
                   cfg["source_probability_tolerance"])
    certificate = Path(cfg["calibration_path"]) if cfg["calibration_path"] else ROOT/"configs/detection_phase2.json"
    threshold = cfg["detection_threshold"]
    calibration = "explicit override"
    calibration_grid_matches = None
    if threshold is None:
        if certificate.exists():
            cert = json.loads(certificate.read_text())
            if cert.get("dictionary_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError("detection certificate does not match dictionary bytes")
            # New calibration records distinguish the public entry module from
            # the actual numerical core.  Legacy core-only records used the
            # solver_sha256 key for this file directly.
            core_hash = cert.get("core_sha256", cert.get("solver_sha256"))
            if core_hash != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
                raise ValueError("detection certificate does not match core_sha256")
            if cert.get("forward_sha256") != hashlib.sha256((SRC/"forward_model_phase2.py").read_bytes()).hexdigest():
                raise ValueError("detection certificate does not match forward_sha256")
            if (cert.get("base_forward_sha256") is not None and
                    cert["base_forward_sha256"] != hashlib.sha256(_forward().BASE_FORWARD_PATH.read_bytes()).hexdigest()):
                raise ValueError("detection certificate does not match base_forward_sha256")
            if cert.get("config_sha256") != configuration_fingerprint(cfg)[1]:
                raise ValueError("detection certificate does not match scientific configuration")
            if cert.get("status") != "validated_clean_null":
                raise ValueError("detection certificate did not pass independent null validation")
            threshold = cert["thresholds"]
            calibration = cert.get("status", "unverified certificate")
            calibration_grid_matches = cert.get("grid_sha256") == hashlib.sha256(np.asarray(e, dtype="<f8").tobytes()).hexdigest()
        else:
            threshold = 10.
            calibration = "uncalibrated provisional threshold"
    if isinstance(threshold, dict):
        threshold = np.array([float(threshold[s]) for s in basis.elements])
    else:
        threshold = np.full(len(basis.elements), float(threshold))
    if np.any(~np.isfinite(threshold)) or np.any(threshold < 0):
        raise ValueError("detection thresholds must be finite and nonnegative")
    if cfg["fit_nuisance"] and len(y) and basis.objective is None:
        basis.objective = _make_objective(basis)
        basis.information_derivatives = _make_information_derivatives(basis)
        # Compile before entering threads.
        initial = np.r_[np.ones(basis.k+basis.nb)/(basis.k+basis.nb), [0., 0., .08, .5, .1, .05]]
        basis.objective(initial, y[0]/max(float(y[0].sum()), 1.))
        mean_jac, survival_jac = basis.information_derivatives
        mean_jac(initial[-6:], initial[:basis.k] @ basis.d)
        survival_jac(initial[-6:])
    def run(row):
        return _fit_one(row, basis, cfg, threshold)
    if cfg["workers"] == 1 or len(y) < 2:
        fitted = [run(row) for row in y]
    else:
        with ThreadPoolExecutor(max_workers=min(int(cfg["workers"]), len(y))) as executor:
            fitted = list(executor.map(run, y))
    m = len(basis.elements)
    out = {"elements": basis.elements,
           "coef": np.stack([r["coef"] for r in fitted]) if fitted else np.empty((0, m)),
           "stderr": np.stack([r["stderr"] for r in fitted]) if fitted else np.empty((0, m)),
           "present": np.stack([r["present"] for r in fitted]) if fitted else np.empty((0, m), bool),
           "deviance": np.array([r["deviance"] for r in fitted]),
           "dof": np.array([r["dof"] for r in fitted]),
           "nuisance": [r["nuisance"] for r in fitted],
           "metadata": {"implementation": "reconstructed_phase2_native_grid", "coefficient_unit": "retained-window net counts",
                        "dictionary_path": str(path), "calibration_status": calibration,
                        "source_grid_bins": len(basis.source_e), "observed_grid_bins": len(e),
                        "full_source_grid_bins": len(basis.full_source_e),
                        "source_grid_sha256": hashlib.sha256(np.asarray(basis.source_e, dtype="<f8").tobytes()).hexdigest(),
                        "full_source_grid_sha256": hashlib.sha256(np.asarray(basis.full_source_e, dtype="<f8").tobytes()).hexdigest(),
                        "observed_grid_sha256": hashlib.sha256(np.asarray(e, dtype="<f8").tobytes()).hexdigest(),
                        "response_grid_policy": "native_source_response_then_single_affine_cdf_to_observed",
                        "source_grid_cropped": basis.source_support["source_grid_cropped"],
                        "source_support": dict(basis.source_support),
                        "discarded_source_mass_per_atom": [{"atom": atom,"fraction":float(mass)} for atom,mass in zip(basis.atom_names,basis.source_discarded_mass)],
                        "discarded_source_mass_note": "Fractions of full-native template input area omitted computationally; these are not probabilities of photons reaching the observed window.",
                        "calibration_grid_matches": calibration_grid_matches,
                        "calibration_scope": "declared clean simulation distribution only; not a real-data or perturbed-spectrum FPR guarantee",
                        "excluded_atoms": basis.excluded}}
    if cfg["return_fitted"]:
        out["fitted_counts"] = np.stack([r["fitted"] for r in fitted]) if fitted else np.empty_like(y)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-fp", type=Path, required=True)
    parser.add_argument("--standards-fp", type=Path, default=None,
                        help="dictionary override; otherwise use configuration or the Phase 2 dictionary")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory {args.output_dir}")
    cfg = load_configuration(args.config) if args.config else _effective_config()
    if args.standards_fp is not None:
        cfg["dictionary_path"] = str(args.standards_fp)
    cfg["return_fitted"] = args.plots
    samples = pd.read_csv(args.sample_fp)
    energy, cols = _energy_columns(samples)
    out = decompose(samples[cols].to_numpy(float), energy, cfg)
    rows = []
    for i in range(len(samples)):
        row = {"sample": str(samples.iloc[i].get("sample", samples.iloc[i].get("sample_id", i))),
               "deviance": out["deviance"][i], "dof": out["dof"][i]}
        for j, el in enumerate(out["elements"]):
            se = out["stderr"][i, j]
            row.update({f"coef_{el}": out["coef"][i, j], f"stderr_{el}": se,
                        f"z_{el}": out["coef"][i, j]/se if np.isfinite(se) and se > 0 else 0.,
                        f"present_{el}": bool(out["present"][i, j])})
        for key, value in out["nuisance"][i].items():
            row[key] = json.dumps(value) if isinstance(value, (dict, list)) else value
        rows.append(row)
    args.output_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(args.output_dir/"decomposition.csv", index=False)
    (args.output_dir/"metadata.json").write_text(json.dumps(out["metadata"], indent=2)+"\n")
    (args.output_dir/"configuration.json").write_text(json.dumps(cfg, indent=2)+"\n")
    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        (args.output_dir/"plots").mkdir()
        np.savez_compressed(args.output_dir/"fitted_counts.npz", observed=samples[cols].to_numpy(float),
                            energy_keV=energy, fitted=out["fitted_counts"])
        for i in range(len(samples)):
            fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
            axes[0].plot(energy, samples[cols].iloc[i], lw=.8, color="black", label="observed")
            axes[0].plot(energy, out["fitted_counts"][i], lw=.8, label="fitted")
            axes[0].legend(); axes[0].set_ylabel("raw counts")
            axes[1].plot(energy, samples[cols].iloc[i]-out["fitted_counts"][i], lw=.8)
            axes[1].set(xlabel="energy (keV)", ylabel="residual counts")
            fig.tight_layout(); fig.savefig(args.output_dir/"plots"/f"spectrum_{i:04d}.png", dpi=140)
            plt.close(fig)
    print(args.output_dir/"decomposition.csv")


if __name__ == "__main__":
    main()
