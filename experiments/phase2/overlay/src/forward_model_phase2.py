"""Native-source to observed-grid detector response for Phase 2.

Phase 1's forward module is imported from its absolute, frozen path; this
module does not modify it. Broadening, the low-energy tail and Si
escape are applied on native source coordinates. The final affine calibration
and source-to-observation rebin are fused into one cumulative-count mapping.
The full-grid reference retains source photons outside the observed window
before a detector response can move them into that window.  Optional support
reduction bounds their omitted contribution rather than declaring them absent.

The sampled Gaussian remains banded O(n_source * radius), not an n_source
squared matrix.  The infinite geometric tail is evaluated on the supplied
finite source grid. The explicit reference path uses the complete native grid.
The production solver uses the audited support helper to select an explicitly
bounded approximation; it never
renormalises a cropped template.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np

BASE_FORWARD_PATH = Path(__file__).resolve().parent / "forward_model.py"


def _base_forward():
    name = "_cse7752_phase2_base_forward_" + hashlib.sha256(
        str(BASE_FORWARD_PATH).encode()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, BASE_FORWARD_PATH)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load frozen forward module {BASE_FORWARD_PATH}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def bin_edges(energy):
    return _base_forward().bin_edges(energy)


def resample(counts, src_E, dst_E):
    return _base_forward().resample(counts, src_E, dst_E)


def resample_affine(counts, src_E, dst_E, offset_keV=0.0, gain=0.0):
    return _base_forward().resample_affine(counts, src_E, dst_E, offset_keV, gain)


def bounded_source_support(src_E, dst_E, probability_tolerance=None):
    """Choose source support with an explicit expected-output transport bound.

    ``None`` returns the complete source grid.  A positive tolerance epsilon
    uses the core's fixed physical bounds: offset +/-0.05 keV, gain +/-1%,
    a,b>=0 with a+6.4*b<=0.06**2, escape shift 1.740 keV, tail fraction <=0.1
    and tail scale <=0.06 keV.  It bounds the expected observed-vector L1
    change per incoming source photon in exact arithmetic; it is not an
    estimator, floating-point, FPR or concentration guarantee.

    The two tail path classes each receive epsilon/4.  The remaining budget
    covers different Gaussian support normalisers after upper source cropping.
    Full source-area normalisation must occur *before* applying the slice.
    See docs/PHASE2_SOURCE_SUPPORT_BOUND.md for the derivation.
    """
    base = _base_forward()
    source, step = base._grid(src_E, "src_E")
    observed, _ = base._grid(dst_E, "dst_E")
    n = len(source)
    common = {
        "full_source_bins": n,
        "full_source_range_keV": [float(source[0]), float(source[-1])],
        "requested_probability_tolerance": probability_tolerance,
        "floating_point_roundoff_included": False,
        "bound_scope": "Fixed input amplitudes and detector parameters: expected observed-vector L1 transport error per incoming source photon, in exact arithmetic. Not fitted-parameter, random-count, FPR or concentration error.",
    }
    if probability_tolerance is None:
        return slice(0, n), {**common, "mode": "full_native_reference",
            "source_start_index": 0, "source_stop_index": n,
            "retained_source_bins": n, "source_grid_cropped": False,
            "mathematical_output_L1_bound_per_input_photon": 0.,
            "gaussian_normalization_L1_bound": 0., "tail_path_L1_bound": 0.}
    epsilon = float(probability_tolerance)
    if not np.isfinite(epsilon) or epsilon <= 0 or epsilon >= .1:
        raise ValueError("source_probability_tolerance must be None or finite and in (0, 0.1)")
    truncate = float(base.GAUSSIAN_TRUNCATE)
    sigma_max = .06 * math.sqrt(max(1., float(source[-1])/6.4))
    radius = int(math.ceil(truncate*sigma_max/step))
    gaussian_padding = radius*step
    tail_epsilon = epsilon/4.
    # Difference of logs avoids overflow in 0.1/(epsilon/4).
    tail_padding = .06*(math.log(.1)-math.log(epsilon)+math.log(4.))
    observed_edges = base.bin_edges(observed)
    inverse = [(observed_edges[[0,-1]]-offset)/(1+gain)
               for offset in (-.05,.05) for gain in (-.01,.01)]
    inverse_low = min(float(x[0]) for x in inverse)
    inverse_high = max(float(x[1]) for x in inverse)
    desired_low = inverse_low-gaussian_padding-2*step
    desired_high = inverse_high+base.SI_ESCAPE_KEV+gaussian_padding+tail_padding+2*step
    source_edges = base.bin_edges(source)
    start = int(np.searchsorted(source_edges, desired_low, side="right")-1)
    stop = int(np.searchsorted(source_edges, desired_high, side="left"))
    start = max(0,min(start,n-2))
    stop = min(n,max(stop,start+2))
    cropped = start != 0 or stop != n
    # Monotone integral bounds both Gaussian tails; the unnormalised discrete
    # denominator is >= its central term, one. L1 is twice the tail probability.
    gaussian_error = 2*math.sqrt(2*math.pi)*(sigma_max/step)*math.erfc(truncate/math.sqrt(2))
    if cropped and gaussian_error > epsilon/2:
        raise ValueError("source_probability_tolerance is below the Gaussian-support normalisation budget; use None for the full native grid")
    error_bound = 2*tail_epsilon+gaussian_error if cropped else 0.
    return slice(start,stop), {**common,
        "requested_probability_tolerance": epsilon,
        "mode": "bounded_source_support_v1",
        "source_start_index": start, "source_stop_index": stop,
        "retained_source_bins": stop-start, "source_grid_cropped": cropped,
        "retained_source_edge_range_keV": [float(source_edges[start]),float(source_edges[stop])],
        "desired_source_edge_range_keV": [desired_low,desired_high],
        "affine_inverse_observed_edge_union_keV": [inverse_low,inverse_high],
        "gaussian_global_radius_bins": radius,
        "gaussian_padding_keV": gaussian_padding,
        "tail_padding_keV": tail_padding,
        "extra_margin_bins": 2,
        "tail_path_budget_per_class": tail_epsilon if cropped else 0.,
        "tail_path_L1_bound": 2*tail_epsilon if cropped else 0.,
        "gaussian_normalization_L1_bound": gaussian_error if cropped else 0.,
        "mathematical_output_L1_bound_per_input_photon": error_bound,
        "physical_parameter_bounds": {"offset_keV": [-.05,.05], "gain": [-.01,.01],
            "sigma64_max_keV": .06, "fano_nonnegative": True,
            "escape_shift_keV": base.SI_ESCAPE_KEV, "tail_fraction_max": .1,
            "tail_tau_max_keV": .06, "gaussian_truncate_sigma": truncate},
    }


def apply_response_to_grid(u, src_E, dst_E, offset_keV=0.0, gain=0.0,
                           a=0.0, b=0.0, escape_frac=0.0, tail_frac=0.0,
                           tau_keV=0.06, return_info=False):
    """Transform native-source bin counts and return observed-window counts.

    Leading batch axes are preserved.  Returned loss diagnostics compare all
    input source counts with final observed counts, including both detector
    response and observation-window losses.  They are not renormalised.
    """
    base = _base_forward()
    source_e, _ = base._grid(src_E, "src_E")
    observed_e, _ = base._grid(dst_E, "dst_E")
    source = base._counts(u, len(source_e))
    transformed = base.broaden(source, source_e, a, b)
    transformed = base.low_energy_tail(transformed, source_e, tail_frac, tau_keV)
    transformed = base.si_escape(transformed, source_e, escape_frac)
    out = base.resample_affine(transformed, source_e, observed_e, offset_keV, gain)
    if return_info:
        before, after = source.sum(axis=-1), out.sum(axis=-1)
        return out, {"input_counts": before, "retained_counts": after,
                     "lost_counts": before-after}
    return out


def make_jax_response_to_grid(src_E, dst_E, *, max_sigma_at_6p4=0.06,
                              truncate=8.0):
    """Capture static source/observed grids for a differentiable response.

    Returned signature: ``response(u, offset_keV, gain, a, b, escape_frac,
    tail_frac, tau_keV, return_info=False)``.  Defaults match the NumPy function.
    The default Gaussian support covers a,b>=0, a+6.4*b<=0.06**2.  Parameter
    bounds are the caller's responsibility; no parameter clipping conceals an
    invalid optimiser step.  Set JAX float64 for count-domain inference.
    """
    if not np.isfinite(max_sigma_at_6p4) or max_sigma_at_6p4 <= 0:
        raise ValueError("max_sigma_at_6p4 must be finite and positive")
    if not np.isfinite(truncate) or truncate < 6:
        raise ValueError("Gaussian truncate must be finite and at least 6")
    base = _base_forward()
    _, jnp = base._jax()
    source_e, step = base._grid(src_E, "src_E")
    observed_e, _ = base._grid(dst_E, "dst_E")
    source_e, observed_e = source_e.copy(), observed_e.copy()
    radius = base._radius_bound(source_e, step, max_sigma_at_6p4, truncate)
    source_edges = base.bin_edges(source_e)
    observed_edges = base.bin_edges(observed_e)
    escape_mask = jnp.asarray(source_e > base.SI_K_EDGE_KEV)
    def response(u, offset_keV=0.0, gain=0.0, a=0.0, b=0.0,
                 escape_frac=0.0, tail_frac=0.0, tau_keV=0.06,
                 return_info=False):
        source = jnp.asarray(u)
        transformed = base._jax_broaden(source, source_e, step, radius, a, b)
        transformed = base._jax_tail(transformed, step, tail_frac, tau_keV)
        escaped = transformed * escape_frac * escape_mask
        transformed = transformed - escaped + base._jax_resample(
            escaped, source_edges, source_edges, -base.SI_ESCAPE_KEV, 0.0)
        # Exactly one final mapping combines calibration and observation grid.
        out = base._jax_resample(transformed, source_edges, observed_edges,
                                 offset_keV, gain)
        if return_info:
            before, after = jnp.sum(source, axis=-1), jnp.sum(out, axis=-1)
            return out, {"input_counts": before, "retained_counts": after,
                         "lost_counts": before-after}
        return out
    return response


def apply_response_to_grid_jax(u, src_E, dst_E, offset_keV=0.0, gain=0.0,
                               a=0.0, b=0.0, escape_frac=0.0, tail_frac=0.0,
                               tau_keV=0.06, return_info=False):
    """JAX twin; close over static NumPy grids when applying ``jax.jit``."""
    response = make_jax_response_to_grid(src_E, dst_E)
    return response(u, offset_keV, gain, a, b, escape_frac, tail_frac,
                    tau_keV, return_info)


def make_jax_survival_to_grid(src_E, dst_E, *, max_sigma_at_6p4=0.06,
                              truncate=8.0):
    """Return ``R(theta).T @ ones(n_observed)`` on the complete source grid.

    The returned callable takes the seven physical response parameters but no
    counts array.  Its output length is n_source.  For native unit templates D,
    ``D @ survival(theta)`` gives retained observed areas.  ``jax.jacfwd`` gives
    all retention derivatives without repeatedly transforming every template.
    """
    base = _base_forward()
    jax, jnp = base._jax()
    source_e, _ = base._grid(src_E, "src_E")
    response = make_jax_response_to_grid(source_e, dst_E,
        max_sigma_at_6p4=max_sigma_at_6p4, truncate=truncate)
    def survival(offset_keV=0.0, gain=0.0, a=0.0, b=0.0,
                 escape_frac=0.0, tail_frac=0.0, tau_keV=0.06):
        def retained_total(source):
            return jnp.sum(response(source, offset_keV, gain, a, b,
                                    escape_frac, tail_frac, tau_keV))
        return jax.grad(retained_total)(jnp.zeros(len(source_e)))
    return survival
