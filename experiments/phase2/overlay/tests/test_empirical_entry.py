"""Thin-entry dispatch and evidence labelling; no fitted-model statistics."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CORE_SHA256 = "cc99c147157fed2dd1771c30290fb66922d2ce48991bc0c96e6c72c2d40f060c"
FROZEN_SHA256 = "914c7a30078d0a0558f56bd70ffacd8d4629adf8cf1605a1d71b6aa49799efda"


@pytest.fixture(scope="module")
def entry():
    spec = importlib.util.spec_from_file_location("empirical_entry_test", ROOT/"src/poisson_decomp_phase1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def fake_fit(entry, monkeypatch):
    calls = []
    def fit(counts, energy, config):
        calls.append((counts, energy, dict(config)))
        return {"metadata": {"calibration_status": "explicit override"}}
    monkeypatch.setattr(entry, "_CORE_DECOMPOSE", fit)
    return calls


def test_core_bytes_are_the_frozen_guard(entry):
    assert hashlib.sha256((ROOT/"src/poisson_decomp_core.py").read_bytes()).hexdigest() == CORE_SHA256
    assert entry.poisson_stderr_floor is entry._CORE.poisson_stderr_floor
    assert entry._effective_config is entry._CORE._effective_config


def test_profile_states_empirical_scope_and_preserves_strict_failure(entry):
    profile = json.loads(entry._EMPIRICAL_CONFIG_PATH.read_text())
    assert profile["status"] == "empirical_clean_null_only"
    assert profile["confidence95_passed"] is False
    assert profile["is_validated_confidence_certificate"] is False
    assert profile["strict_candidate_status"] == "failed_candidate"
    assert profile["observed_max_FPR"] <= profile["target_fpr"]
    assert profile["max_one_sided_CP_upper"] > profile["target_fpr"]
    assert profile["frozen_spec_sha256"] == FROZEN_SHA256
    assert profile["validation_scores_or_truth_read"] is True


def test_default_dispatch_uses_exact_frozen_map_and_labels_scope(entry, fake_fit):
    result = entry.decompose(np.zeros((1, 2)), np.array([1., 2.]))
    profile = json.loads(entry._EMPIRICAL_CONFIG_PATH.read_text())
    assert fake_fit[0][2]["detection_threshold"] == profile["thresholds"]
    metadata = result["metadata"]
    assert metadata["calibration_status"] == "empirical_clean_null_only"
    assert metadata["confidence95_passed"] is False
    binding = metadata["entry_binding"]
    assert binding["core_sha256"] == CORE_SHA256
    assert binding["frozen_spec_sha256"] == FROZEN_SHA256
    assert binding["input_grid_matches_validation"] is False
    assert binding["model_config_sha256"] == hashlib.sha256(entry._EMPIRICAL_CONFIG_PATH.read_bytes()).hexdigest()


def test_actual_frozen_source_when_available_matches_thresholds(entry):
    source = ROOT/"outputs/rebuild_phase1_guard_calibration_01/frozen/frozen_spec.json"
    if not source.is_file():
        pytest.skip("Original run evidence is not present in this source-only copy")
    profile = json.loads(entry._EMPIRICAL_CONFIG_PATH.read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest() == FROZEN_SHA256
    assert profile["thresholds"] == json.loads(source.read_text())["thresholds"]


def test_scientific_change_without_explicit_detection_rejected(entry):
    with pytest.raises(ValueError, match="Scientific configuration changed"):
        entry._prepare_configuration({"background_knots": 12})


def test_runtime_and_output_changes_preserve_scientific_binding(entry, fake_fit):
    entry.decompose(np.zeros((1, 2)), np.array([1., 2.]), {"workers": 1, "return_fitted": True})
    assert fake_fit[0][2]["workers"] == 1
    assert fake_fit[0][2]["return_fitted"] is True


def test_equivalent_dictionary_bytes_at_another_path_are_allowed(entry, fake_fit, tmp_path):
    destination = tmp_path/"dictionary.csv"
    destination.write_bytes(Path(entry.DEFAULT_CONFIG["dictionary_path"]).read_bytes())
    entry.decompose(np.zeros((1, 2)), np.array([1., 2.]), {"dictionary_path": str(destination)})
    assert fake_fit[0][2]["dictionary_path"] == str(destination)


def test_explicit_threshold_bypasses_empirical_profile_without_claim(entry, fake_fit, monkeypatch, tmp_path):
    monkeypatch.setattr(entry, "_EMPIRICAL_CONFIG_PATH", tmp_path/"not_present.json")
    result = entry.decompose(np.zeros((1, 2)), np.array([1., 2.]),
                            {"background_knots": 12, "detection_threshold": 7.})
    assert fake_fit[0][2]["detection_threshold"] == 7.
    assert result["metadata"]["calibration_status"] == "explicit override"
    assert result["metadata"]["entry_binding"]["empirical_profile_used"] is False


def test_explicit_strict_certificate_is_delegated(entry, fake_fit):
    result = entry.decompose(np.zeros((1, 2)), np.array([1., 2.]), {"calibration_path": "strict.json"})
    assert fake_fit[0][2]["calibration_path"] == "strict.json"
    assert fake_fit[0][2]["detection_threshold"] is None
    assert result["metadata"]["entry_binding"]["mode"] == "explicit_strict_certificate"


def test_unchanged_core_still_rejects_failed_confidence_certificate(entry):
    failed = ROOT/"outputs/rebuild_phase1_guard_calibration_01/validation/failed_candidate.json"
    if not failed.is_file():
        pytest.skip("Original strict validation evidence is not present in this source-only copy")
    with pytest.raises(ValueError, match="did not pass independent null validation"):
        entry._CORE_DECOMPOSE(np.zeros((1, 2)), np.array([1., 2.]), {"calibration_path": str(failed)})


def test_modified_empirical_config_is_rejected(entry, monkeypatch, tmp_path):
    profile = json.loads(entry._EMPIRICAL_CONFIG_PATH.read_text())
    profile["thresholds"]["Fe"] += 1
    destination = tmp_path/"changed.json"
    destination.write_text(json.dumps(profile))
    monkeypatch.setattr(entry, "_EMPIRICAL_CONFIG_PATH", destination)
    with pytest.raises(ValueError, match="configuration bytes changed"):
        entry._prepare_configuration(None)


def test_cli_dispatch_has_no_recursion_and_restores_core(entry, fake_fit, monkeypatch):
    previous = entry._CORE.decompose
    def cli():
        assert entry._CORE.decompose is entry.decompose
        return entry._CORE.decompose(np.zeros((1, 2)), np.array([1., 2.]), None)
    monkeypatch.setattr(entry._CORE, "main", cli)
    result = entry.main()
    assert len(fake_fit) == 1
    assert result["metadata"]["calibration_status"] == "empirical_clean_null_only"
    assert entry._CORE.decompose is previous


def test_cli_restores_core_after_exception(entry, monkeypatch):
    previous = entry._CORE.decompose
    def cli():
        raise RuntimeError("deliberate CLI failure")
    monkeypatch.setattr(entry._CORE, "main", cli)
    with pytest.raises(RuntimeError, match="deliberate CLI failure"):
        entry.main()
    assert entry._CORE.decompose is previous
