"""Regression checks for a count-functional information consistency guard.

These are algebraic/synthetic checks, not statistical null calibration. The
regular full-Fisher lower bound is not asserted as a sampling-variance theorem
for biased, boundary, or support-selected estimators.
"""
from importlib import util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def _solver():
    spec = util.spec_from_file_location("poisson_information_guard_test", ROOT / "src/poisson_decomp.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_inactive_fixture(overdispersed=False):
    """One active amplitude and one tiny unknown amplitude excluded by cutoff.

    A dominant component transfers counts between bins without losing total
    area. The tiny component has a retention derivative at rounding scale.
    Keeping only that nuisance derivative while dropping its amplitude
    direction used to produce a finite standard error around 1e-35.
    """
    source = np.eye(2)
    transformed = np.asarray([[0.5, 0.5], [0.0, 0.9]])
    amplitudes = np.asarray([1000.0, 1e-20])

    def mean_derivative(theta, mixture):
        jacobian = np.zeros((2, 6))
        jacobian[:, 0] = [-0.001 * mixture[0],
                          0.001 * mixture[0] - 1e-16 * mixture[1]]
        return jacobian

    def retention_derivative(theta):
        jacobian = np.zeros((2, 6))
        jacobian[1, 0] = -1e-16
        return jacobian

    basis = SimpleNamespace(k=2, d=source, b=np.empty((0, 2)),
                            group=np.asarray([0, 1]), elements=["Fe", "Cu"],
                            information_derivatives=(mean_derivative, retention_derivative))
    y = amplitudes @ transformed
    if overdispersed:
        y = np.asarray([1000.0, 0.0])
    return y, basis, amplitudes, np.zeros(6), transformed


def test_floor_preserves_larger_uncertainties_and_infinite_uncertainty():
    coef = np.asarray([4.0, 9.0, 16.0, 0.0])
    stderr = np.asarray([0.01, 8.0, np.inf, 0.0])
    before_coef, before_stderr = coef.copy(), stderr.copy()
    guarded = _solver().poisson_stderr_floor(coef, stderr, 2.0)
    np.testing.assert_array_equal(guarded, [np.sqrt(8.0), 8.0, np.inf, 0.0])
    np.testing.assert_array_equal(coef, before_coef)
    np.testing.assert_array_equal(stderr, before_stderr)


def test_floor_broadcasts_quasi_poisson_inflation_per_spectrum():
    coef = np.asarray([[4.0, 9.0], [16.0, 25.0]])
    stderr = np.asarray([[0.01, 10.0], [8.0, 1.0]])
    phi = np.asarray([1.0, 4.0])
    guarded = _solver().poisson_stderr_floor(coef, stderr, phi)
    np.testing.assert_array_equal(guarded, [[2.0, 10.0], [8.0, 10.0]])
    assert np.all(guarded**2 >= phi[:, None] * coef)


def test_floor_is_idempotent_and_does_not_increase_detection_scores():
    solver = _solver()
    coef = np.geomspace(1e-20, 1e6, 20)
    phi = 1.7
    stderr = np.sqrt(phi * coef) * np.where(np.arange(20) % 2, 0.1, 2.0)
    once = solver.poisson_stderr_floor(coef, stderr, phi)
    twice = solver.poisson_stderr_floor(coef, once, phi)
    np.testing.assert_array_equal(once, twice)
    assert np.all(coef / once <= coef / stderr)
    np.testing.assert_array_less(coef / once, np.sqrt(coef / phi) * (1 + 1e-12))


@pytest.mark.parametrize("overdispersed", [False, True])
def test_tiny_inactive_amplitude_cannot_get_nuisance_only_near_zero_group_error(overdispersed):
    solver = _solver()
    y, basis, amplitudes, theta, transformed = _tiny_inactive_fixture(overdispersed)
    coef, stderr, atom_stderr, dev, dof, phi, nullity, mean = solver._fisher(
        y, basis, amplitudes, theta, transformed, True)
    np.testing.assert_array_equal(coef, amplitudes * transformed.sum(axis=1))
    np.testing.assert_array_equal(mean, amplitudes @ transformed)
    assert stderr[1] >= np.sqrt(phi * coef[1])
    assert coef[1] / stderr[1] <= np.sqrt(coef[1] / phi) * (1 + 1e-12)
    # The change must not give the inactive atom a new BIC uncertainty or alter
    # the active atom's information, which drives support selection.
    assert np.isinf(atom_stderr[1])
    np.testing.assert_allclose(atom_stderr[0], np.sqrt(phi * 1000.0), rtol=1e-12)
    assert phi == max(1.0, dev / dof)


@pytest.mark.parametrize("phi", [0.5, np.nan, np.inf])
def test_invalid_inflation_is_not_silently_certified_by_the_guard(phi):
    with pytest.raises(ValueError, match="inflation"):
        _solver().poisson_stderr_floor([1.0], [1.0], phi)


@pytest.mark.parametrize("coef, stderr", [([-1.0], [1.0]), ([np.nan], [1.0]),
                                         ([1.0], [np.nan]), ([1.0], [-1.0])])
def test_invalid_uncertainties_or_counts_are_rejected(coef, stderr):
    with pytest.raises(ValueError):
        _solver().poisson_stderr_floor(coef, stderr, 1.0)
