"""Experimental evaluation of a predictor whose null validation failed.

The original fail-closed calibration entry is preserved byte for byte as
poisson_decomp_calibration_entry.py. Continuous core/response/dictionary science
and the calibration-only frozen thresholds are unchanged. This entry exists
only for post-failure evaluation, not acceptance or validation.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
STATUS = "experimental_frozen_thresholds_failed_validation"
_CORE_PATH = SRC / "poisson_decomp_phase2_core.py"
_EXPERIMENTAL_CONFIG_PATH = ROOT / "configs/phase2_frozen_experimental.json"
_EXPERIMENTAL_CONFIG_SHA256 = "8e614d837cf9ce564811323062e32aed11f1d545c451c069d9cbe7554efdd29a"

def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _load_core():
    name = "_cse7752_poisson_core_" + hashlib.sha256(str(_CORE_PATH).encode()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _CORE_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]

_CORE = _load_core()
_CORE_DECOMPOSE = _CORE.decompose

def __getattr__(name):
    return getattr(_CORE, name)

def _prepare_configuration(config):
    cfg = _CORE._effective_config(config)
    pipeline, fingerprint = _CORE.configuration_fingerprint(cfg)
    binding = {"entry_sha256":_sha(__file__), "core_sha256":_sha(_CORE_PATH),
        "forward_sha256":_sha(SRC/"forward_model_phase2.py"),
        "base_forward_sha256":_sha(SRC/"forward_model.py"),
        "scientific_config_sha256":fingerprint}
    if cfg["detection_threshold"] is not None:
        return cfg, {**binding, "mode":"explicit_threshold", "experimental_profile_used":False}
    if cfg["calibration_path"] is not None:
        return cfg, {**binding, "mode":"explicit_strict_certificate", "experimental_profile_used":False}
    if _sha(_EXPERIMENTAL_CONFIG_PATH) != _EXPERIMENTAL_CONFIG_SHA256:
        raise ValueError("Experimental failed-validation configuration bytes changed")
    profile = json.loads(_EXPERIMENTAL_CONFIG_PATH.read_text())
    if (profile.get("status") != STATUS or profile.get("empirical_target_passed") is not False
            or profile.get("confidence95_passed") is not False
            or profile.get("is_validated_confidence_certificate") is not False
            or profile.get("accepted_model") is not False):
        raise ValueError("Failed validation must remain failed and experimental")
    if _sha(SRC/"poisson_decomp_calibration_entry.py") != profile["calibration_entry_sha256"]:
        raise ValueError("Original calibration entry snapshot changed")
    for name in ("core_sha256", "forward_sha256", "base_forward_sha256"):
        if binding[name] != profile[name]:
            raise ValueError("Experimental profile physical source binding changed: "+name)
    if _sha(cfg["dictionary_path"]) != profile["dictionary_sha256"]:
        raise ValueError("Experimental profile dictionary bytes changed")
    if fingerprint != profile["config_sha256"] or pipeline != profile["pipeline_config"]:
        raise ValueError("Experimental frozen science changed; provide an explicit development threshold")
    for item in profile["evidence"].values():
        if _sha(ROOT/item["path"]) != item["sha256"]:
            raise ValueError("Immutable failed-validation evidence changed")
    frozen = json.loads((ROOT/profile["evidence"]["frozen"]["path"]).read_text())
    if profile["thresholds"] != frozen["thresholds"]:
        raise ValueError("Experimental thresholds differ from the calibration-only frozen map")
    cfg["detection_threshold"] = dict(profile["thresholds"])
    return cfg, {**binding, "mode":STATUS, "experimental_profile_used":True,
        "experimental_only":True, "accepted_model":False,
        "post_failure_evaluation_decision":True,
        "empirical_target_passed":False, "confidence95_passed":False,
        "is_validated_confidence_certificate":False,
        "validation_status":profile["validation_status"],
        "validation_criterion":profile["validation_criterion"],
        "failed_validation_elements":profile["failed_validation_elements"],
        "observed_max_FPR":profile["observed_max_FPR"],
        "max_one_sided_CP_upper":profile["max_one_sided_CP_upper"],
        "model_config_sha256":_EXPERIMENTAL_CONFIG_SHA256,
        "frozen_spec_sha256":profile["frozen_spec_sha256"],
        "validation_record_sha256":profile["validation_record_sha256"],
        "validation_start_spec_sha256":profile["validation_start_spec_sha256"],
        "calibration_entry_sha256":profile["calibration_entry_sha256"],
        "validation_grid_sha256":profile["grid_sha256"],
        "validation_sample_counts":profile["sample_counts"], "claim_scope":profile["claim_scope"]}

def decompose(counts, energy_keV, config=None):
    cfg, binding = _prepare_configuration(config)
    out = _CORE_DECOMPOSE(counts, energy_keV, cfg)
    metadata = dict(out.get("metadata", {}))
    if binding["experimental_profile_used"]:
        metadata["core_threshold_dispatch_status"] = metadata.get("calibration_status")
        metadata.update(calibration_status=STATUS, empirical_target_passed=False,
            confidence95_passed=False, accepted_model=False, experimental_only=True,
            validation_status="failed_empirical_candidate",
            failed_validation_elements=binding["failed_validation_elements"],
            calibration_scope=binding["claim_scope"])
        grid = hashlib.sha256(np.asarray(energy_keV, dtype="<f8").tobytes()).hexdigest()
        binding["input_grid_matches_validation"] = grid==binding["validation_grid_sha256"]
    metadata["entry_binding"] = binding
    out["metadata"] = metadata
    return out

def main():
    previous = _CORE.decompose
    try:
        _CORE.decompose = decompose
        return _CORE.main()
    finally:
        _CORE.decompose = previous

if __name__=="__main__":
    main()
