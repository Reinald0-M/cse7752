"""Numerical inverse checks with explicit constructed truth.

The clean tests isolate coefficient accuracy with an identifiable subset of the
real measured dictionary. The response-recovery test independently implements
Gaussian transport and affine bin integration and does not import the new
forward operator or the acceptance harness. No certified concentrations or
reference line strengths are assumed.
"""
from importlib import util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr


ROOT = Path(__file__).resolve().parents[1]
DICT = ROOT / "data/txrf-bruker-standards/txrf_std_data.csv"


def _solver():
    spec = util.spec_from_file_location("solver_recovery_external_load", ROOT / "src/poisson_decomp.py")
    module = util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def _templates(elements):
    frame = pd.read_csv(DICT)
    names = frame.iloc[:, 0].astype(str).tolist()
    energy = np.asarray(frame.columns[1:], float)
    rows = frame.iloc[[names.index(e) for e in elements], 1:].to_numpy(float)
    return energy, rows / rows.sum(axis=1, keepdims=True)


def _options(elements, **changes):
    out = {"dictionary_path": str(DICT), "elements": list(elements), "fit_nuisance": False, "workers": 1,
           "max_iter": 400, "detection_threshold": 0.0, "return_fitted": True}
    out.update(changes)
    return out


def _aligned(out, elements):
    return np.asarray(out["coef"])[:, [out["elements"].index(e) for e in elements]]


def test_noiseless_clean_measured_mixtures_recover_counts_to_one_per_mille():
    elements = ("Si", "Fe", "Cu", "Zn")
    energy, templates = _templates(elements)
    truth = np.asarray([[100_000., 210_000., 170_000., 80_000.],
                        [43_000., 85_000., 135_000., 97_000.]])
    counts = truth @ templates
    out = _solver().decompose(counts, energy, _options(elements))
    np.testing.assert_allclose(_aligned(out, elements), truth, rtol=1e-3, atol=0)


def test_raw_count_scaling_is_not_removed_by_normalization():
    elements = ("Fe", "Cu")
    energy, templates = _templates(elements)
    base = np.asarray([10_000., 40_000.]) @ templates
    out = _solver().decompose(np.stack([base, 20 * base]), energy, _options(elements))
    estimated = _aligned(out, elements)
    np.testing.assert_allclose(estimated[1], 20 * estimated[0], rtol=1e-3, atol=0)
    np.testing.assert_allclose(estimated[0], [10_000., 40_000.], rtol=1e-3, atol=0)


def test_output_coefficients_are_counts_retained_in_the_observed_window():
    energy, templates = _templates(("Fe",))
    selected = (energy >= 5.8) & (energy <= 6.7)
    pre_response_count = 300_000.
    observed = pre_response_count * templates[:, selected]
    retained_count = observed.sum()
    assert retained_count < 0.98 * pre_response_count  # actual measured K-beta contribution is omitted
    out = _solver().decompose(observed, energy[selected], _options(("Fe",), background_knots=8))
    np.testing.assert_allclose(_aligned(out, ("Fe",))[0, 0], retained_count, rtol=1e-3, atol=0)


def _independent_response(signal, energy, offset, sigma64, escape_fraction):
    """Integrate a source-dependent Gaussian into detector bins, then escape/affine.

    Gaussian bin integrals differ from the solver's implementation by design.
    The input energies are the actual dictionary grid; all truth parameters here
    are a numerical experiment, not instrument-certified reference values.
    """
    width = energy[1] - energy[0]
    edges = np.r_[energy - width / 2, energy[-1] + width / 2]
    variance = 0.5 * sigma64**2 * (1 + np.clip(energy, 0, None) / 6.4)
    sigma = np.sqrt(variance)
    kernel = np.diff(ndtr((edges[:, None] - energy[None, :]) / sigma[None, :]), axis=0)
    broadened = kernel @ signal

    def shift_histogram(values, shift):
        cumulative = np.r_[0.0, np.cumsum(values)]
        return np.diff(np.interp(edges - shift, edges, cumulative, left=0, right=cumulative[-1]))

    escaping = np.where(energy > 1.839, broadened, 0) * escape_fraction
    escaped = broadened - escaping + shift_histogram(escaping, -1.740)
    return shift_histogram(escaped, offset)


def test_noiseless_response_recovery_with_an_independent_forward_implementation():
    elements = ("Si", "Fe", "Cu", "Zn")
    energy, templates = _templates(elements)
    rng = np.random.default_rng(901001)
    truth_counts = rng.uniform(500_000., 1_200_000., size=len(elements))
    offset = 0.013
    sigma64 = 0.025
    expected = _independent_response(truth_counts @ templates, energy, offset, sigma64, 0.01)
    expected += 1.0  # a constant continuum, represented exactly by the cubic B-spline partition
    out = _solver().decompose(expected[None, :], energy,
                              _options(elements, fit_nuisance=True))
    nuisance = out["nuisance"][0]
    assert abs(nuisance["offset_keV"] - offset) <= 0.002, nuisance
    assert abs(nuisance["sigma64_keV"] - sigma64) <= 0.003, nuisance
