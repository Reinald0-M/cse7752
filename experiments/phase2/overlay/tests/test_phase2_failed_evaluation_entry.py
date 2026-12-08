"""Failed-evaluation entry binding checks, not new statistical evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STATUS = "experimental_frozen_thresholds_failed_validation"


@pytest.fixture(scope="module")
def entry():
    spec = importlib.util.spec_from_file_location("failed_phase2_entry_test", ROOT/"src/poisson_decomp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_fit(entry, monkeypatch):
    calls = []
    output = {"coef":np.array([[3.]]), "stderr":np.array([[2.]]),
              "present":np.array([[True]]), "metadata":{"calibration_status":"explicit override"}}
    def fit(counts, energy, config):
        calls.append((counts, energy, dict(config)))
        return dict(output)
    monkeypatch.setattr(entry, "_CORE_DECOMPOSE", fit)
    return calls, output


def test_exact_calibration_entry_and_failed_records_are_retained(entry):
    profile = json.loads(entry._EXPERIMENTAL_CONFIG_PATH.read_text())
    preserved = ROOT/"src/poisson_decomp_calibration_entry.py"
    assert hashlib.sha256(preserved.read_bytes()).hexdigest()==profile["calibration_entry_sha256"]
    assert profile["status"]==STATUS
    assert profile["accepted_model"] is False
    assert profile["empirical_target_passed"] is False
    assert profile["confidence95_passed"] is False
    assert profile["is_validated_confidence_certificate"] is False
    original = json.loads((ROOT/profile["evidence"]["failed_validation"]["path"]).read_text())
    frozen = json.loads((ROOT/profile["evidence"]["frozen"]["path"]).read_text())
    assert original["status"]=="failed_empirical_candidate"
    assert profile["thresholds"]==frozen["thresholds"]==original["thresholds"]
    assert profile["failed_validation_elements"]=={
        name:row for name,row in original["validation"]["per_element"].items() if not row["empirical_passed"]}


def test_default_dispatch_preserves_inputs_outputs_and_qualifies_failure(entry, fake_fit):
    calls, output = fake_fit
    counts = np.zeros((1,2)); energy = np.array([1.,2.])
    result = entry.decompose(counts,energy)
    assert calls[0][0] is counts and calls[0][1] is energy
    profile = json.loads(entry._EXPERIMENTAL_CONFIG_PATH.read_text())
    assert calls[0][2]["detection_threshold"]==profile["thresholds"]
    assert result["coef"] is output["coef"] and result["stderr"] is output["stderr"]
    assert result["present"] is output["present"]
    metadata = result["metadata"]
    assert metadata["calibration_status"]==STATUS
    assert metadata["empirical_target_passed"] is False
    assert metadata["accepted_model"] is False
    assert metadata["experimental_only"] is True
    assert metadata["entry_binding"]["post_failure_evaluation_decision"] is True
    assert metadata["failed_validation_elements"]==profile["failed_validation_elements"]


def test_unannounced_science_change_cannot_reuse_frozen_map(entry):
    with pytest.raises(ValueError,match="science changed"):
        entry._prepare_configuration({"max_iter":401})


def test_explicit_threshold_remains_an_unclaimed_core_delegation(entry, fake_fit):
    calls, _ = fake_fit
    result = entry.decompose(np.zeros((1,2)),np.array([1.,2.]),{"max_iter":401,"detection_threshold":5.})
    assert calls[0][2]["detection_threshold"]==5.
    assert result["metadata"]["calibration_status"]=="explicit override"
    assert result["metadata"]["entry_binding"]["experimental_profile_used"] is False


def test_same_data_bytes_and_runtime_settings_are_allowed(entry, fake_fit, tmp_path):
    dictionary = tmp_path/"same.csv"
    dictionary.write_bytes(Path(entry.DEFAULT_CONFIG["dictionary_path"]).read_bytes())
    calls, _ = fake_fit
    entry.decompose(np.zeros((1,2)),np.array([1.,2.]),
        {"dictionary_path":str(dictionary),"workers":1,"return_fitted":True})
    assert calls[0][2]["workers"]==1 and calls[0][2]["return_fitted"] is True


def test_even_a_locally_repinned_map_cannot_change_frozen_thresholds(entry, monkeypatch, tmp_path):
    # Temporary interface-corruption fixture; no production profile is edited.
    profile = json.loads(entry._EXPERIMENTAL_CONFIG_PATH.read_text())
    element = next(iter(profile["thresholds"]))
    profile["thresholds"][element] += 1
    destination = tmp_path/"bad-map.json"
    destination.write_text(json.dumps(profile))
    monkeypatch.setattr(entry,"_EXPERIMENTAL_CONFIG_PATH",destination)
    monkeypatch.setattr(entry,"_EXPERIMENTAL_CONFIG_SHA256",hashlib.sha256(destination.read_bytes()).hexdigest())
    with pytest.raises(ValueError,match="differ from the calibration-only frozen map"):
        entry._prepare_configuration(None)


def test_failed_model_cannot_claim_acceptance(entry, monkeypatch, tmp_path):
    profile = json.loads(entry._EXPERIMENTAL_CONFIG_PATH.read_text())
    profile["accepted_model"] = True
    destination = tmp_path/"bad-qualification.json"
    destination.write_text(json.dumps(profile))
    monkeypatch.setattr(entry,"_EXPERIMENTAL_CONFIG_PATH",destination)
    monkeypatch.setattr(entry,"_EXPERIMENTAL_CONFIG_SHA256",hashlib.sha256(destination.read_bytes()).hexdigest())
    with pytest.raises(ValueError,match="must remain failed and experimental"):
        entry._prepare_configuration(None)


def test_cli_restores_core_and_does_not_recurse(entry, fake_fit, monkeypatch):
    previous = entry._CORE.decompose
    def cli():
        return entry._CORE.decompose(np.zeros((1,2)),np.array([1.,2.]))
    monkeypatch.setattr(entry._CORE,"main",cli)
    result = entry.main()
    assert len(fake_fit[0])==1
    assert result["metadata"]["calibration_status"]==STATUS
    assert entry._CORE.decompose is previous
