"""Linear, count-conserving detector-response operators.

Arrays use the final axis for energy bins; leading batch axes are preserved.
Grids contain uniformly spaced bin *centres*.  Counts are expected counts per
bin, not densities.  Every operator retains photons or loses them through the
finite grid boundary: none renormalises a cropped spectrum back to unit area.

``broaden`` uses a sampled, source-energy-dependent Gaussian, truncated at
eight standard deviations.  Its denominator includes off-grid target bins,
so an edge source correctly loses photons.  The exponential tail is an exact
discrete geometric kernel (including its infinite lower-energy continuation).

JAX is imported lazily.  ``make_jax_response`` captures a fixed NumPy grid and
fixed kernel support, allowing differentiation/JIT with respect to all response
parameters without materialising an n_bins-by-n_bins matrix.  Its default
support covers a,b >= 0 and a + 6.4*b <= 0.06**2.  Callers should enable JAX
float64 when comparing with the NumPy implementation.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import lfilter

SI_K_EDGE_KEV = 1.839
SI_ESCAPE_KEV = 1.740
DEFAULT_TAIL_TAU_KEV = 0.06
GAUSSIAN_TRUNCATE = 8.0


def _grid(energy, name="energy"):
    e = np.asarray(energy, dtype=float)
    if e.ndim != 1 or len(e) < 2 or not np.isfinite(e).all():
        raise ValueError(f"{name} must be a finite 1D grid with at least two bins")
    d = np.diff(e)
    step = float(d[0])
    if step <= 0 or not np.allclose(d, step, rtol=1e-7, atol=1e-12):
        raise ValueError(f"{name} must be strictly increasing and uniformly spaced")
    return e, step


def bin_edges(energy):
    """Return n+1 edges for a uniform grid of n bin centres."""
    e, step = _grid(energy)
    return np.r_[e - 0.5 * step, e[-1] + 0.5 * step]


def _counts(counts, n):
    u = np.asarray(counts, dtype=float)
    if u.ndim < 1 or u.shape[-1] != n:
        raise ValueError("counts must have final dimension equal to grid length")
    if not np.isfinite(u).all() or np.any(u < 0):
        raise ValueError("counts must be finite and nonnegative")
    return u


def _fraction(value, name):
    x = float(value)
    if not np.isfinite(x) or not 0 <= x <= 1:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return x


def resample_affine(counts, src_E, dst_E, offset_keV=0.0, gain=0.0):
    """Rebin and recalibrate in a single cumulative-count interpolation.

    A source photon of energy e is observed at e*(1+gain)+offset_keV.
    The cumulative count outside the source range is constant, which naturally
    represents zero incoming photons and loss outside the destination window.
    """
    src, _ = _grid(src_E, "src_E")
    dst, _ = _grid(dst_E, "dst_E")
    u = _counts(counts, len(src))
    offset_keV, gain = float(offset_keV), float(gain)
    if not np.isfinite(offset_keV) or not np.isfinite(gain) or gain <= -1:
        raise ValueError("offset must be finite and gain must be finite and > -1")
    if gain == 0 and offset_keV == 0 and np.array_equal(src, dst):
        return u.copy()
    source_edges = bin_edges(src)
    query = (bin_edges(dst) - offset_keV) / (1.0 + gain)
    flat = u.reshape((-1, len(src)))
    out = np.empty((len(flat), len(dst)), dtype=float)
    for i, row in enumerate(flat):
        cdf = np.r_[0.0, np.cumsum(row)]
        out[i] = np.diff(np.interp(query, source_edges, cdf))
    return out.reshape(u.shape[:-1] + (len(dst),))


def resample(counts, src_E, dst_E):
    """Conservatively rebin counts from source to destination bin centres."""
    return resample_affine(counts, src_E, dst_E)


def recalibrate(u, E, offset_keV=0.0, gain=0.0):
    """Apply an affine energy calibration on the existing observation grid."""
    return resample_affine(u, E, E, offset_keV, gain)


def broaden(u, E, a=0.0, b=0.0, *, truncate=GAUSSIAN_TRUNCATE):
    """Add Gaussian variance a+b*max(E,0), in keV squared.

    Normalisation is over the full truncated source kernel, including positions
    outside the measured window.  Thus no photons are reflected or folded back
    at an edge.  The existing measured standard's resolution is not removed.
    """
    e, step = _grid(E)
    counts = _counts(u, len(e))
    a, b = float(a), float(b)
    if not np.isfinite(a + b) or min(a, b) < 0:
        raise ValueError("Fano parameters a and b must be finite and nonnegative")
    if not np.isfinite(truncate) or truncate < 6:
        raise ValueError("Gaussian truncate must be finite and at least 6")
    variance = a + b * np.maximum(e, 0.0)
    if not np.any(variance > 0):
        return counts.copy()
    radius = max(1, int(math.ceil(truncate * np.sqrt(variance.max()) / step)))
    offsets = np.arange(-radius, radius + 1)
    safe_variance = np.maximum(variance, np.finfo(float).tiny)
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(-0.5 * (offsets[:, None] * step) ** 2 / safe_variance)
    weights /= weights.sum(axis=0, keepdims=True)
    out = np.zeros_like(counts)
    n = len(e)
    for k, offset in enumerate(offsets):
        if offset >= n or offset <= -n:
            continue
        if offset >= 0:
            out[..., offset:] += counts[..., : n - offset] * weights[k, : n - offset]
        else:
            out[..., : n + offset] += counts[..., -offset:] * weights[k, -offset:]
    return out


def si_escape(u, E, frac=0.0):
    """Move ``frac`` of photons above the Si K edge down by 1.740 keV."""
    e, _ = _grid(E)
    counts = _counts(u, len(e))
    frac = _fraction(frac, "escape fraction")
    if frac == 0:
        return counts.copy()
    escaped = frac * counts * (e > SI_K_EDGE_KEV)
    return counts - escaped + recalibrate(escaped, e, offset_keV=-SI_ESCAPE_KEV)


def low_energy_tail(u, E, frac=0.0, tau_keV=DEFAULT_TAIL_TAU_KEV):
    """Mix in an exponential tail towards lower energies.

    With q=exp(-bin_width/tau), the discrete kernel is (1-q)*q**j for
    j=0,1,... .  Its infinite mass is one; mass past the lower grid edge is
    lost.  A reverse first-order filter evaluates this without truncation.
    """
    e, step = _grid(E)
    counts = _counts(u, len(e))
    frac = _fraction(frac, "tail fraction")
    tau = float(tau_keV)
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau_keV must be finite and positive")
    if frac == 0:
        return counts.copy()
    q = np.exp(-step / tau)
    tail = lfilter([1.0 - q], [1.0, -q], counts[..., ::-1], axis=-1)[..., ::-1]
    return (1.0 - frac) * counts + frac * tail


def _loss_info(source, result):
    before, after = source.sum(axis=-1), result.sum(axis=-1)
    return {"input_counts": before, "retained_counts": after, "lost_counts": before - after}


def apply_response(u, E, offset_keV=0.0, gain=0.0, a=0.0, b=0.0,
                   escape_frac=0.0, tail_frac=0.0,
                   tau_keV=DEFAULT_TAIL_TAU_KEV, return_info=False):
    """Compose broaden -> low tail -> Si escape -> affine calibration."""
    e, _ = _grid(E)
    source = _counts(u, len(e))
    out = broaden(source, e, a, b)
    out = low_energy_tail(out, e, tail_frac, tau_keV)
    out = si_escape(out, e, escape_frac)
    out = recalibrate(out, e, offset_keV, gain)
    return (out, _loss_info(source, out)) if return_info else out


def _jax():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError("JAX twins require the optional CPU jax and jaxlib packages") from exc
    return jax, jnp


def _jax_resample(u, source_edges, dest_edges, offset_keV, gain):
    jax, jnp = _jax()
    arr = jnp.asarray(u)
    src = jnp.asarray(source_edges)
    query = (jnp.asarray(dest_edges) - offset_keV) / (1.0 + gain)
    flat = arr.reshape((-1, arr.shape[-1]))
    def one(row):
        cumulative = jnp.concatenate([jnp.zeros((1,), row.dtype), jnp.cumsum(row)])
        return jnp.diff(jnp.interp(query, src, cumulative))
    result = jax.vmap(one)(flat)
    return result.reshape(arr.shape[:-1] + (len(dest_edges) - 1,))


def resample_affine_jax(u, src_E, dst_E, offset_keV=0.0, gain=0.0):
    """JAX twin; source/destination grids must be static at tracing time."""
    return _jax_resample(u, bin_edges(src_E), bin_edges(dst_E), offset_keV, gain)


def resample_jax(u, src_E, dst_E):
    return resample_affine_jax(u, src_E, dst_E)


def recalibrate_jax(u, E, offset_keV=0.0, gain=0.0):
    edges = bin_edges(E)
    return _jax_resample(u, edges, edges, offset_keV, gain)


def _jax_broaden(u, e, step, radius, a, b):
    jax, jnp = _jax()
    arr = jnp.asarray(u)
    n = arr.shape[-1]
    shifts = jnp.arange(-radius, radius + 1)
    variance = jnp.maximum(a + b * jnp.maximum(jnp.asarray(e), 0.0), 1e-24)
    weights = jnp.exp(-0.5 * (shifts[:, None] * step) ** 2 / variance)
    weights = weights / jnp.sum(weights, axis=0, keepdims=True)
    targets = shifts[:, None] + jnp.arange(n)[None, :]
    valid = (targets >= 0) & (targets < n)
    safe_targets = jnp.clip(targets, 0, n - 1)
    kernel = weights * valid
    def one(row):
        contributions = row[None, :] * kernel
        return jnp.zeros_like(row).at[safe_targets.ravel()].add(contributions.ravel())
    out = jax.vmap(one)(arr.reshape((-1, n)))
    return out.reshape(arr.shape)


def _radius_bound(e, step, max_sigma_at_6p4=0.06, truncate=GAUSSIAN_TRUNCATE):
    # Maximum over a,b>=0, a+6.4*b <= sigma64**2 and all source energies.
    max_sigma = max_sigma_at_6p4 * math.sqrt(max(1.0, float(np.max(e)) / 6.4))
    return max(1, int(math.ceil(truncate * max_sigma / step)))


def broaden_jax(u, E, a=0.0, b=0.0, *, radius=None):
    """JAX twin with static support covering the declared solver bounds.

    Set ``radius`` explicitly if using widths beyond a+6.4*b <= 0.06**2.
    Grids must be static at tracing time, while u/a/b remain differentiable.
    """
    e, step = _grid(E)
    radius = _radius_bound(e, step) if radius is None else int(radius)
    if radius < 1:
        raise ValueError("radius must be positive")
    return _jax_broaden(u, e, step, radius, a, b)


def _jax_tail(u, step, frac, tau_keV):
    jax, jnp = _jax()
    arr = jnp.asarray(u)
    q = jnp.exp(-step / tau_keV)
    reverse = arr[..., ::-1]
    # Composition of affine recurrences: f_right(f_left(x)).  A parallel
    # associative scan avoids a long unrolled loop and is stable for q<1.
    def combine(left, right):
        al, bl = left
        ar, br = right
        return ar * al, ar * bl + br
    _, tail = jax.lax.associative_scan(
        combine, (jnp.full_like(reverse, q), (1.0 - q) * reverse), axis=-1)
    return (1.0 - frac) * arr + frac * tail[..., ::-1]


def low_energy_tail_jax(u, E, frac=0.0, tau_keV=DEFAULT_TAIL_TAU_KEV):
    _, step = _grid(E)
    return _jax_tail(u, step, frac, tau_keV)


def si_escape_jax(u, E, frac=0.0):
    _, jnp = _jax()
    e, _ = _grid(E)
    arr = jnp.asarray(u)
    moved = frac * arr * (jnp.asarray(e) > SI_K_EDGE_KEV)
    return arr - moved + recalibrate_jax(moved, e, -SI_ESCAPE_KEV)


def make_jax_response(E, *, max_sigma_at_6p4=0.06, truncate=GAUSSIAN_TRUNCATE):
    """Capture static geometry and return a differentiable response callable.

    Signature matches :func:`apply_response`.  Parameters must obey physical
    bounds supplied by the caller; no clipping conceals an invalid optimiser
    step.  The support bound can be enlarged for other detector models.
    """
    if not np.isfinite(max_sigma_at_6p4) or max_sigma_at_6p4 <= 0:
        raise ValueError("max_sigma_at_6p4 must be finite and positive")
    if not np.isfinite(truncate) or truncate < 6:
        raise ValueError("Gaussian truncate must be finite and at least 6")
    _, jnp = _jax()
    e, step = _grid(E)
    radius = _radius_bound(e, step, max_sigma_at_6p4, truncate)
    edges = bin_edges(e)
    edge_mask = jnp.asarray(e > SI_K_EDGE_KEV)
    def response(u, offset_keV=0.0, gain=0.0, a=0.0, b=0.0,
                 escape_frac=0.0, tail_frac=0.0,
                 tau_keV=DEFAULT_TAIL_TAU_KEV, return_info=False):
        source = jnp.asarray(u)
        out = _jax_broaden(source, e, step, radius, a, b)
        out = _jax_tail(out, step, tail_frac, tau_keV)
        escaped = out * escape_frac * edge_mask
        out = out - escaped + _jax_resample(escaped, edges, edges, -SI_ESCAPE_KEV, 0.0)
        out = _jax_resample(out, edges, edges, offset_keV, gain)
        if return_info:
            before, after = jnp.sum(source, axis=-1), jnp.sum(out, axis=-1)
            return out, {"input_counts": before, "retained_counts": after, "lost_counts": before-after}
        return out
    return response


def apply_response_jax(u, E, offset_keV=0.0, gain=0.0, a=0.0, b=0.0,
                       escape_frac=0.0, tail_frac=0.0,
                       tau_keV=DEFAULT_TAIL_TAU_KEV, return_info=False):
    """JAX composition; close over a static NumPy E when calling ``jax.jit``."""
    response = make_jax_response(E)
    return response(u, offset_keV, gain, a, b, escape_frac, tail_frac, tau_keV, return_info)


def make_jax_survival(E, *, max_sigma_at_6p4=0.06, truncate=GAUSSIAN_TRUNCATE):
    """Return a differentiable callable computing ``R(theta).T @ ones``.

    The callable accepts the seven physical response parameters in the same
    order as :func:`make_jax_response`, without the initial counts argument:
    ``survival(offset_keV, gain, a, b, escape_frac, tail_frac, tau_keV)``.
    It returns one retained fraction per source bin.  Consequently a batch of
    source templates ``D`` has retained areas ``D @ survival(...)``.  Applying
    ``jax.jacfwd`` to the callable permits differentiation of these areas
    without transforming every source template for each nuisance parameter.

    This is the exact adjoint of the declared discrete response, obtained by
    reverse differentiation of a total-count functional.  It includes all
    boundary losses and does not assume the survival fractions equal one.
    The grid and Gaussian support are static, as in ``make_jax_response``.
    """
    jax, jnp = _jax()
    e, _ = _grid(E)
    response = make_jax_response(e, max_sigma_at_6p4=max_sigma_at_6p4, truncate=truncate)
    def survival(offset_keV=0.0, gain=0.0, a=0.0, b=0.0,
                 escape_frac=0.0, tail_frac=0.0,
                 tau_keV=DEFAULT_TAIL_TAU_KEV):
        def retained_total(source):
            return jnp.sum(response(source, offset_keV, gain, a, b,
                                    escape_frac, tail_frac, tau_keV))
        return jax.grad(retained_total)(jnp.zeros(len(e)))
    return survival


# A concise alias for callers describing the same ordered response composition.
compose = apply_response
