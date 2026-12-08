"""Public-API checks using raw measured-template counts, not harness scenarios.

This suite intentionally loads the solver exactly as the external referee does:
by file path, without registering its module or changing sys.path.
"""
from importlib import util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import xlogy


ROOT = Path(__file__).resolve().parents[1]
DICT = ROOT / "data/txrf-bruker-standards/txrf_std_data.csv"


def _load_solver():
    spec = util.spec_from_file_location("solver_contract_external_load", ROOT / "src/poisson_decomp.py")
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _measured_templates(elements=("Si", "Fe", "Cu", "Zn")):
    frame = pd.read_csv(DICT)
    names = frame.iloc[:, 0].astype(str).tolist()
    energy = np.asarray(frame.columns[1:], float)
    spectra = frame.iloc[[names.index(e) for e in elements], 1:].to_numpy(float)
    spectra = spectra / spectra.sum(axis=1, keepdims=True)
    return energy, spectra


def _config(**changes):
    config = {"dictionary_path": str(DICT), "fit_nuisance": False, "workers": 1, "max_iter": 800,
              "elements": ["Si", "Fe", "Cu", "Zn"], "detection_threshold": 0.0,
              "return_fitted": True}
    config.update(changes)
    return config


def test_file_path_import_and_call_from_another_working_directory(tmp_path, monkeypatch):
    energy, templates = _measured_templates()
    counts = np.asarray([[12_000., 90_000., 35_000., 24_000.]]) @ templates
    before_y, before_e = counts.copy(), energy.copy()
    monkeypatch.chdir(tmp_path)
    solver = _load_solver()
    out = solver.decompose(counts, energy, _config())
    elements = out["elements"]
    assert len(elements) == len(set(elements))
    assert all(isinstance(e, str) for e in elements)
    assert set(elements) == {"Si", "Fe", "Cu", "Zn"}
    for key in ("coef", "stderr", "present"):
        assert np.asarray(out[key]).shape == (1, len(elements)), key
    coef = np.asarray(out["coef"])
    stderr = np.asarray(out["stderr"])
    assert np.isfinite(coef).all() and (coef >= 0).all()
    assert not np.isnan(stderr).any() and (stderr >= 0).all()
    assert np.asarray(out["present"]).dtype == np.bool_
    assert np.asarray(out["deviance"]).shape == (1,)
    assert np.asarray(out["dof"]).shape == (1,)
    assert np.isfinite(out["deviance"]).all()
    assert (np.asarray(out["dof"]) > 0).all()
    assert (np.asarray(out["dof"]) <= energy.size).all()
    assert len(out["nuisance"]) == 1 and isinstance(out["nuisance"][0], dict)
    np.testing.assert_array_equal(counts, before_y)
    np.testing.assert_array_equal(energy, before_e)


def test_reported_deviance_matches_returned_raw_count_mean():
    energy, templates = _measured_templates()
    counts = np.asarray([[23_000., 71_000., 19_000., 40_000.]]) @ templates
    out = _load_solver().decompose(counts, energy, _config())
    mean = np.asarray(out["fitted_counts"])
    assert mean.shape == counts.shape and (mean >= 0).all()
    assert (mean[counts > 0] > 0).all()
    direct = 2 * (xlogy(counts, counts) - xlogy(counts, mean) - counts + mean).sum(axis=1)
    direct = np.maximum(direct, 0)
    np.testing.assert_allclose(out["deviance"], direct, rtol=1e-8, atol=1e-6)


def test_zero_count_spectrum_does_not_create_element_detections():
    energy, _ = _measured_templates()
    out = _load_solver().decompose(np.zeros((2, energy.size)), energy,
                                   _config(detection_threshold=10.0))
    np.testing.assert_allclose(out["coef"], 0, rtol=0, atol=1e-8)
    assert not np.asarray(out["present"]).any()
    assert np.isfinite(out["deviance"]).all()
    assert not np.isnan(out["stderr"]).any()
    np.testing.assert_allclose(out["deviance"], 0, rtol=0, atol=1e-6)


@pytest.mark.parametrize("bad_value", [-1.0, np.nan, np.inf])
def test_invalid_raw_counts_are_rejected(bad_value):
    energy = np.linspace(1.0, 10.0, 100)
    counts = np.zeros((1, energy.size)); counts[0, 25] = bad_value
    with pytest.raises(ValueError):
        _load_solver().decompose(counts, energy, _config())


@pytest.mark.parametrize("case", ["one_dimensional_counts", "mismatched_bins", "nonuniform",
                                  "descending", "duplicate_energy", "nonfinite_energy"])
def test_invalid_shapes_or_energy_coordinates_are_rejected(case):
    energy = np.linspace(1.0, 10.0, 100)
    counts = np.zeros((1, energy.size))
    if case == "one_dimensional_counts":
        counts = counts[0]
    elif case == "mismatched_bins":
        counts = counts[:, :-1]
    elif case == "nonuniform":
        energy[10] += 0.002
    elif case == "descending":
        energy = energy[::-1]
    elif case == "duplicate_energy":
        energy[10] = energy[9]
    else:
        energy[10] = np.nan
    with pytest.raises(ValueError):
        _load_solver().decompose(counts, energy, _config())
