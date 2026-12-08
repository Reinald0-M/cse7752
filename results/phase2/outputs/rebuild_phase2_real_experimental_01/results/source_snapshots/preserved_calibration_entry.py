"""Phase 2 entry point for native-grid spectral decomposition.

The accepted Phase 1 entry/core/forward files remain independently available.
Phase 2 is a new implementation requiring its own frozen clean-null profile.
Empirical validation and descriptive confidence bounds are reported separately;
no real-data or population-FPR guarantee is implied.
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
_CORE_PATH = SRC / "poisson_decomp_phase2_core.py"
_EMPIRICAL_CONFIG_PATH = ROOT / "configs/phase2_frozen_empirical.json"
_EMPIRICAL_CONFIG_SHA256 = "PHASE2_PROFILE_NOT_YET_PUBLISHED"
_FROZEN_SPEC_SHA256 = "PHASE2_THRESHOLDS_NOT_YET_FROZEN"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_core():
    name = "_cse7752_poisson_core_" + hashlib.sha256(str(_CORE_PATH).encode()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _CORE_PATH)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {_CORE_PATH}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_CORE = _load_core()
# Save the original callable before the CLI temporarily dispatches through the
# entry point. Otherwise core.main -> entry.decompose -> core.decompose recurses.
_CORE_DECOMPOSE = _CORE.decompose


def __getattr__(name):
    return getattr(_CORE, name)


def _prepare_configuration(config):
    cfg = _CORE._effective_config(config)
    pipeline, fingerprint = _CORE.configuration_fingerprint(cfg)
    binding = {
        "entry_sha256": _sha(__file__), "core_sha256": _sha(_CORE_PATH),
        "forward_sha256": _sha(SRC / "forward_model_phase2.py"),
        "base_forward_sha256": _sha(SRC / "forward_model.py"),
        "scientific_config_sha256": fingerprint,
    }
    if cfg["detection_threshold"] is not None:
        return cfg, {**binding, "mode": "explicit_threshold", "empirical_profile_used": False}
    if cfg["calibration_path"] is not None:
        if not str(cfg["calibration_path"]).strip():
            raise ValueError("calibration_path must be a nonempty explicit path")
        return cfg, {**binding, "mode": "explicit_strict_certificate", "empirical_profile_used": False}
    if not _EMPIRICAL_CONFIG_PATH.is_file():
        raise ValueError("Phase 2 has no published detection profile; supply an explicit development threshold or use poisson_decomp_phase1.py")
    if _sha(_EMPIRICAL_CONFIG_PATH) != _EMPIRICAL_CONFIG_SHA256:
        raise ValueError("Frozen empirical model configuration bytes changed")
    profile = json.loads(_EMPIRICAL_CONFIG_PATH.read_text())
    if (profile.get("status") != "empirical_clean_null_only"
            or profile.get("confidence95_passed") is not False
            or profile.get("is_validated_confidence_certificate") is not False):
        raise ValueError("Empirical profile must not claim a passed confidence certificate")
    if profile.get("frozen_spec_sha256") != _FROZEN_SPEC_SHA256:
        raise ValueError("Empirical profile does not bind the calibration-only frozen specification")
    if binding["core_sha256"] != profile["core_sha256"]:
        raise ValueError("Frozen empirical profile does not match numerical core bytes")
    if binding["forward_sha256"] != profile["forward_sha256"]:
        raise ValueError("Frozen empirical profile does not match forward-model bytes")
    if binding["base_forward_sha256"] != profile["base_forward_sha256"]:
        raise ValueError("Frozen empirical profile does not match base forward-model bytes")
    if _sha(cfg["dictionary_path"]) != profile["dictionary_sha256"]:
        raise ValueError("Frozen empirical profile does not match dictionary bytes")
    if fingerprint != profile["config_sha256"] or pipeline != profile["pipeline_config"]:
        raise ValueError("Scientific configuration changed; supply an explicit threshold or a new independently validated profile")
    cfg["detection_threshold"] = dict(profile["thresholds"])
    return cfg, {**binding, "mode": "empirical_clean_null_only", "empirical_profile_used": True,
        "model_config_sha256": _EMPIRICAL_CONFIG_SHA256,
        "model_config_path": str(_EMPIRICAL_CONFIG_PATH),
        "frozen_spec_sha256": profile["frozen_spec_sha256"],
        "validation_record_sha256": profile["validation_record_sha256"],
        "confidence95_passed": False, "confidence95_used_as_gate": False,
        "validation_criterion": profile["validation_criterion"],
        "validation_status": profile["validation_status"],
        "empirical_target_passed": profile["empirical_target_passed"],
        "observed_max_FPR": profile["observed_max_FPR"],
        "max_one_sided_CP_upper": profile["max_one_sided_CP_upper"],
        "validation_grid_sha256": profile["grid_sha256"],
        "validation_sample_counts": profile["sample_counts"],
        "claim_scope": profile["claim_scope"]}


def decompose(counts, energy_keV, config=None):
    """Call the unchanged core with a transparently labelled frozen threshold map."""
    cfg, binding = _prepare_configuration(config)
    out = _CORE_DECOMPOSE(counts, energy_keV, cfg)
    metadata = dict(out.get("metadata", {}))
    if binding["empirical_profile_used"]:
        metadata["core_threshold_dispatch_status"] = metadata.get("calibration_status")
        metadata["calibration_status"] = "empirical_clean_null_only"
        metadata["confidence95_passed"] = False
        grid_hash = hashlib.sha256(np.asarray(energy_keV, dtype="<f8").tobytes()).hexdigest()
        binding["input_grid_matches_validation"] = grid_hash == binding["validation_grid_sha256"]
        metadata["calibration_grid_matches"] = binding["input_grid_matches_validation"]
        metadata["calibration_scope"] = binding["claim_scope"]
    metadata["entry_binding"] = binding
    out["metadata"] = metadata
    return out


def main():
    # Reuse the original CLI, its parser and all output code. Restrict the patch
    # to this call and restore it even if parsing/fitting/output raises.
    previous = _CORE.decompose
    try:
        _CORE.decompose = decompose
        return _CORE.main()
    finally:
        _CORE.decompose = previous


if __name__ == "__main__":
    main()
