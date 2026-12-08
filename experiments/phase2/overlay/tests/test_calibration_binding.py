"""Interface guards for calibration identity; no statistical calibration occurs.

Every certificate below is a deliberately labelled MOCK in pytest's temporary
directory. Its status/threshold fields emulate the release interface only: the
fixture contains no empirical FPR estimates or validation observations, cannot
be used as a production certificate, and is never written under configs/.
"""
from importlib import util
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def mock_bound_solver(tmp_path):
    """Copy source bytes so tamper checks never edit a running production file."""
    code = tmp_path / "MOCK_source_identity_fixture"
    code.mkdir()
    # Exercise the strict core certificate interface independently of the
    # entry point's explicitly labelled empirical-only default configuration.
    core = ROOT / "src/poisson_decomp_core.py"
    shutil.copyfile(core if core.exists() else ROOT / "src/poisson_decomp.py",
                    code / "poisson_decomp.py")
    shutil.copyfile(ROOT / "src/forward_model.py", code / "forward_model.py")
    dictionary = tmp_path / "MOCK_dictionary_copy.csv"
    shutil.copyfile(ROOT / "data/txrf-bruker-standards/txrf_std_data.csv", dictionary)
    spec = util.spec_from_file_location("calibration_guard_temporary_solver", code / "poisson_decomp.py")
    solver = util.module_from_spec(spec)
    spec.loader.exec_module(solver)
    energy = np.asarray(pd.read_csv(dictionary, nrows=0).columns[1:], dtype=float)
    certificate_path = tmp_path / "MOCK_INTERFACE_ONLY_NOT_A_CALIBRATION.json"
    config = {"dictionary_path": str(dictionary), "elements": ["Fe", "Cu"],
              "fit_nuisance": False, "workers": 1, "max_iter": 10,
              "background_knots": 8, "calibration_path": str(certificate_path),
              "detection_threshold": None}
    certificate = {
        "_fixture_kind": "MOCK_INTERFACE_GUARD_ONLY_NOT_STATISTICAL_CALIBRATION",
        "_warning": "No null data were generated; no FPR claim is made by this fixture.",
        "dictionary_sha256": _sha256(dictionary),
        "solver_sha256": _sha256(code / "poisson_decomp.py"),
        "forward_sha256": _sha256(code / "forward_model.py"),
        "config_sha256": solver.configuration_fingerprint(config)[1],
        "grid_sha256": hashlib.sha256(np.asarray(energy, dtype="<f8").tobytes()).hexdigest(),
        "status": "validated_clean_null",  # interface emulation only; see warning above
        "thresholds": {"Fe": 10.0, "Cu": 10.0},
    }
    certificate_path.write_text(json.dumps(certificate, indent=2) + "\n")
    return {"solver": solver, "config": config, "certificate": certificate,
            "certificate_path": certificate_path, "dictionary": dictionary,
            "code": code, "energy": energy}


def _call(fixture, config=None, energy=None):
    energy = fixture["energy"] if energy is None else energy
    return fixture["solver"].decompose(np.zeros((1, len(energy))), energy,
                                       fixture["config"] if config is None else config)


def test_mock_matching_identities_pass_interface_guard(mock_bound_solver):
    metadata = _call(mock_bound_solver)["metadata"]
    assert metadata["calibration_status"] == "validated_clean_null"
    assert metadata["calibration_grid_matches"] is True
    # This only checks the interface's scope disclosure. It is not an empirical
    # validation of the deliberately artificial MOCK certificate.
    scope = metadata["calibration_scope"].lower()
    assert "clean" in scope and "not" in scope and "real-data" in scope
    assert "perturbed" in scope


def test_dictionary_binding_checks_bytes_not_only_path(mock_bound_solver):
    dictionary = mock_bound_solver["dictionary"]
    dictionary.write_bytes(dictionary.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="dictionary bytes"):
        _call(mock_bound_solver)


@pytest.mark.parametrize("filename, field", [("poisson_decomp.py", "solver_sha256"),
                                            ("forward_model.py", "forward_sha256")])
def test_source_binding_rejects_changed_temporary_source_bytes(mock_bound_solver, filename, field):
    source = mock_bound_solver["code"] / filename
    source.write_bytes(source.read_bytes() + b"\n# MOCK source-identity tamper test only\n")
    with pytest.raises(ValueError, match=field):
        _call(mock_bound_solver)


def test_changed_scientific_configuration_invalidates_mock_certificate(mock_bound_solver):
    config = {**mock_bound_solver["config"], "background_knots": 12}
    with pytest.raises(ValueError, match="scientific configuration"):
        _call(mock_bound_solver, config=config)


@pytest.mark.parametrize("status", ["uncalibrated", "validation_failed", "pending", "MOCK", None])
def test_unvalidated_status_is_rejected_even_when_hashes_match(mock_bound_solver, status):
    certificate = dict(mock_bound_solver["certificate"])
    if status is None:
        certificate.pop("status")
    else:
        certificate["status"] = status
    mock_bound_solver["certificate_path"].write_text(json.dumps(certificate) + "\n")
    with pytest.raises(ValueError, match="independent null validation"):
        _call(mock_bound_solver)


def test_execution_and_output_options_do_not_change_scientific_fingerprint(mock_bound_solver):
    solver = mock_bound_solver["solver"]
    config = mock_bound_solver["config"]
    before_pipeline, before_hash = solver.configuration_fingerprint(config)
    changed = {**config, "workers": 2, "return_fitted": True}
    after_pipeline, after_hash = solver.configuration_fingerprint(changed)
    assert after_pipeline == before_pipeline
    assert after_hash == before_hash
    metadata = _call(mock_bound_solver, config=changed)["metadata"]
    assert metadata["calibration_grid_matches"] is True
    assert metadata["calibration_status"] == "validated_clean_null"


@pytest.mark.parametrize("key, value", [("background_knots", 12), ("fit_nuisance", True),
                                       ("max_iter", 20), ("lbfgs_memory", 50),
                                       ("min_observable_area", 0.05),
                                       ("cluster_elimination", False),
                                       ("max_cluster_checks", 1), ("elements", ["Fe"])])
def test_scientific_options_change_fingerprint(mock_bound_solver, key, value):
    solver = mock_bound_solver["solver"]
    config = mock_bound_solver["config"]
    _, original = solver.configuration_fingerprint(config)
    _, changed = solver.configuration_fingerprint({**config, key: value})
    assert changed != original


def test_grid_mismatch_is_disclosed_without_real_world_fpr_claim(mock_bound_solver):
    # A shifted but still valid uniform grid changes the grid identity while
    # retaining the same dictionary, source, configuration, and MOCK status.
    shifted_grid = mock_bound_solver["energy"] + 0.001
    metadata = _call(mock_bound_solver, energy=shifted_grid)["metadata"]
    assert metadata["calibration_grid_matches"] is False
    scope = metadata["calibration_scope"].lower()
    assert "clean" in scope and "not" in scope and "real-data" in scope
    assert "perturbed" in scope
