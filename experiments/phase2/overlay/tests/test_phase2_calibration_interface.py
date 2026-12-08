"""Synthetic interface checks; these fixtures are not calibration evidence."""
import importlib.util
from pathlib import Path
import types

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT/relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decision(n_val=2000, fp=0, criterion="cp95", common_valid=True, positive_cal=True):
    tool = load("phase2_criterion_test", "tools/calibrate_detection.py")
    cal = np.ones((1000, 1), bool) if positive_cal else np.zeros((1000, 1), bool)
    val = np.ones((n_val, 1), bool)
    detected = np.zeros((n_val, 1), bool); detected[:fp] = True
    return tool.summarise_null_validation(["Fe"], cal, val, np.zeros_like(cal), detected,
        np.array([10.]), .001, .95, criterion=criterion, common_valid=common_valid)


def test_cp95_remains_the_default_and_does_not_accept_small_zero_fp_sample():
    outcome = decision()
    assert outcome["status"] == "failed_candidate"
    assert outcome["passed"] is False
    assert outcome["empirical_target_passed"] is True
    assert outcome["confidence95_passed"] is False
    assert outcome["per_element"]["Fe"]["one_sided_CP_upper"] > .001


def test_empirical_observations_do_not_become_confidence_certificate():
    outcome = decision(fp=1, criterion="empirical")
    assert outcome["status"] == "empirical_clean_null_only"
    assert outcome["passed"] is True
    assert outcome["empirical_target_passed"] is True
    assert outcome["confidence95_passed"] is False
    assert outcome["per_element"]["Fe"]["empirical_FPR_validation"] == .0005


def test_empirical_failure_is_preserved():
    outcome = decision(fp=3, criterion="empirical")
    assert outcome["status"] == "failed_empirical_candidate"
    assert outcome["passed"] is False


def test_empirical_requires_positive_calibration_counts_and_stable_model():
    assert decision(criterion="empirical", positive_cal=False)["passed"] is False
    assert decision(criterion="empirical", common_valid=False)["passed"] is False


def test_empirical_status_is_never_upgraded_even_if_descriptive_cp95_passes():
    outcome = decision(n_val=6000, criterion="empirical")
    assert outcome["confidence95_passed"] is True
    assert outcome["status"] == "empirical_clean_null_only"
    assert decision(n_val=6000, criterion="cp95")["status"] == "validated_clean_null"


def test_yaml_solver_child_and_relative_paths(tmp_path, monkeypatch):
    tool = load("phase2_config_test", "tools/evaluate_development.py")
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    path = tmp_path/"dataset.yaml"
    path.write_text("description: physical provenance\nsolver:\n  dictionary_path: data/new.csv\n  calibration_path: configs/new.json\n  workers: 2\n")
    config = tool.read_config(path)
    assert config == {"dictionary_path": str(tmp_path/"data/new.csv"),
                      "calibration_path": str(tmp_path/"configs/new.json"), "workers": 2}


def test_physical_source_digest_records_core_extension_and_base_but_not_entry_release_constants(tmp_path, monkeypatch):
    tool = load("phase2_source_test", "tools/evaluate_development.py")
    src = tmp_path/"src"; src.mkdir()
    files = {"poisson_decomp.py": "# entry release A\n",
             "poisson_decomp_phase2_core.py": "# core numerical model\n",
             "forward_model_phase2.py": "# extension\n",
             "forward_model.py": "# fixed base\n", "synthetic-gen.py": "# generator\n"}
    for name, value in files.items():
        (src/name).write_text(value)
    dictionary = tmp_path/"generation.csv"; dictionary.write_text("fixed reference bytes\n")
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "GENERATION_DICTIONARY", dictionary)
    forward = types.SimpleNamespace(__file__=str(src/"forward_model_phase2.py"),
                                    BASE_FORWARD_PATH=src/"forward_model.py")
    core = types.SimpleNamespace(__file__=str(src/"poisson_decomp_phase2_core.py"), SRC=src,
                                 _forward=lambda:forward)
    entry = types.SimpleNamespace(_CORE_PATH=src/"poisson_decomp_phase2_core.py", _CORE=core)
    first = tool.source_snapshot(entry)
    assert first["core_sha256"] == first["phase2_core_sha256"]
    assert first["forward_sha256"] == first["phase2_forward_sha256"]
    assert first["base_forward_sha256"] == tool.file_sha256(src/"forward_model.py")
    (src/"poisson_decomp.py").write_text("# entry release B\n")
    published = tool.source_snapshot(entry)
    assert published["entry_sha256"] != first["entry_sha256"]
    assert published["physical_model_sha256"] == first["physical_model_sha256"]
    (src/"poisson_decomp_phase2_core.py").write_text("# changed physical fit\n")
    assert tool.source_snapshot(entry)["physical_model_sha256"] != first["physical_model_sha256"]
