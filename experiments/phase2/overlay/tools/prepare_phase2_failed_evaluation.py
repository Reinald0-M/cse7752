"""Prepare a separate experimental entry after a failed Phase 2 null test.

This records a post-failure decision to evaluate the already frozen predictor.
It cannot publish an accepted/validated profile and never changes thresholds.
Only this evaluation worktree is written; original calibration resources are
copied byte for byte and remain failed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STATUS = "experimental_frozen_thresholds_failed_validation"
EVIDENCE = Path("configs/evidence/phase2_failed_null_validation")

ENTRY_SOURCE = '''"""Experimental evaluation of a predictor whose null validation failed.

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
_EXPERIMENTAL_CONFIG_SHA256 = "__PROFILE_SHA256__"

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
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def prepare(run):
    run = Path(run).resolve()
    if not (run/"failed_empirical_candidate.json").is_file() and (run/"results").is_dir():
        run = run/"results"
    files = {"frozen":run/"frozen_thresholds_unvalidated.json",
             "failed_validation":run/"failed_empirical_candidate.json",
             "validation_start":run/"validation_start_spec.json", "run_manifest":run/"run_manifest.json"}
    records = {key:json.loads(path.read_text()) for key,path in files.items()}
    frozen, candidate, start, manifest = (records[key] for key in
        ("frozen", "failed_validation", "validation_start", "run_manifest"))
    require(manifest["status"]=="completed" and manifest["candidate_status"]=="failed_empirical_candidate",
            "The original empirical validation must be complete and failed")
    require(candidate["status"]=="failed_empirical_candidate" and candidate["empirical_target_passed"] is False
            and candidate["confidence95_passed"] is False and candidate["is_validated_confidence_certificate"] is False,
            "The failed candidate must not be relabelled passed")
    frozen_hash, failed_hash, start_hash = (sha(files[key]) for key in ("frozen", "failed_validation", "validation_start"))
    require(frozen_hash==candidate["frozen_spec_sha256"]==start["frozen_spec_sha256"], "Frozen hash mismatch")
    require(start_hash==candidate["validation_start_spec_sha256"], "Validation-start hash mismatch")
    require(candidate["thresholds"]==frozen["thresholds"] and candidate["elements"]==frozen["elements"],
            "Experimental evaluation cannot change any frozen threshold")
    require(candidate["validation_criterion"]==frozen["validation_criterion"]==start["validation_criterion"]=="empirical",
            "Validation criterion changed")
    require(datetime.fromisoformat(frozen["frozen_at_utc"])<=datetime.fromisoformat(start["started_utc"]),
            "Freeze must precede validation")
    for name in ("source_unchanged", "dictionary_unchanged", "all_scores_finite", "all_fit_values_valid"):
        require(candidate["validation"][name] is True, "Continuous-fit validity/binding failed: "+name)
    rows = candidate["validation"]["per_element"]
    failed = {}
    for element,row in rows.items():
        n, fp = row["n_absent_validation"], row["FP_validation"]
        require(n>0 and row["n_absent_calibration"]>0 and isinstance(fp,int) and 0<=fp<=n,
                "Invalid empirical validation counts")
        require(row["empirical_FPR_validation"]==fp/n, "Recorded empirical FPR is inconsistent")
        if fp/n>candidate["target_fpr"]:
            failed[element] = dict(row)
    require(failed and set(rows)==set(candidate["elements"]), "No actual recorded empirical failure was found")
    entry_path = ROOT/"src/poisson_decomp.py"
    original_entry = entry_path.read_bytes()
    require(hashlib.sha256(original_entry).hexdigest()==candidate["entry_sha256"],
            "Evaluation must begin from the exact calibration-time entry")
    util = load(ROOT/"tools/evaluate_development.py", "_phase2_failed_evaluation_util")
    calibration_entry = load(entry_path, "_phase2_original_calibration_entry")
    before = util.source_snapshot(calibration_entry)
    for key in ("entry_sha256", "core_sha256", "forward_sha256", "base_forward_sha256",
                "physical_model_sha256", "generator_sha256", "generation_dictionary_sha256"):
        require(before[key]==candidate[key]==frozen[key]==start[key], "Physical/entry source mismatch: "+key)
    config = calibration_entry._effective_config(None)
    pipeline, config_hash = calibration_entry.configuration_fingerprint(config)
    require(config_hash==candidate["config_sha256"] and pipeline==candidate["pipeline_config"], "Default scientific fit changed")
    require(sha(config["dictionary_path"])==candidate["dictionary_sha256"], "Default dictionary changed")
    profile_path = ROOT/"configs/phase2_frozen_experimental.json"
    record_path = ROOT/"configs/phase2_failed_evaluation_preparation.json"
    calibration_copy = ROOT/"src/poisson_decomp_calibration_entry.py"
    require(not profile_path.exists() and not record_path.exists() and not calibration_copy.exists(),
            "Refusing to overwrite an existing experimental preparation")
    evidence = {key:{"path":str(EVIDENCE/path.name), "sha256":sha(path)} for key,path in files.items()}
    profile = {"schema_version":1, "status":STATUS, "accepted_model":False,
        "experimental_only":True, "post_failure_evaluation_decision":True,
        "empirical_target_passed":False, "confidence95_passed":False,
        "is_validated_confidence_certificate":False,
        "validation_status":candidate["status"], "validation_criterion":"empirical",
        "calibration_entry_sha256":candidate["entry_sha256"], "failed_validation_elements":failed,
        "observed_max_FPR":max(row["empirical_FPR_validation"] for row in rows.values()),
        "max_one_sided_CP_upper":max(row["one_sided_CP_upper"] for row in rows.values()),
        "total_validation_false_positives":sum(row["FP_validation"] for row in rows.values()),
        "frozen_spec_sha256":frozen_hash, "validation_record_sha256":failed_hash,
        "validation_start_spec_sha256":start_hash, "frozen_at_utc":frozen["frozen_at_utc"],
        "validation_started_utc":start["started_utc"], "evidence":evidence,
        **{key:candidate[key] for key in ("core_sha256", "forward_sha256", "base_forward_sha256",
            "dictionary_sha256", "physical_model_sha256", "config_sha256", "pipeline_config",
            "thresholds", "elements", "threshold_rule", "score_floor", "safety_factor", "grid_sha256",
            "sample_counts", "seeds", "distribution", "target_fpr", "confidence", "validation")},
        "thresholds_changed":False,
        "claim_scope":"Post-failure experimental evaluation only. The predeclared empirical clean-null validation failed. The same calibration-only frozen thresholds and continuous predictor are evaluated without adjustment. This is not an accepted/validated model, and it gives no real-data, perturbed-data, population-FPR or concentration guarantee."}
    profile_bytes = json_bytes(profile)
    profile_hash = hashlib.sha256(profile_bytes).hexdigest()
    experimental_source = ENTRY_SOURCE.replace("__PROFILE_SHA256__", profile_hash).encode()
    compile(experimental_source, str(entry_path), "exec")
    (ROOT/EVIDENCE).mkdir(parents=True, exist_ok=False)
    for key,path in files.items():
        shutil.copyfile(path, ROOT/evidence[key]["path"])
    with calibration_copy.open("xb") as stream:
        stream.write(original_entry)
    with profile_path.open("xb") as stream:
        stream.write(profile_bytes)
    require(entry_path.read_bytes()==original_entry, "Entry changed concurrently")
    descriptor, temporary = tempfile.mkstemp(dir=entry_path.parent, prefix=".experimental-entry-")
    try:
        with os.fdopen(descriptor,"wb") as stream:
            stream.write(experimental_source)
        os.replace(temporary,entry_path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    experiment = load(entry_path, "_phase2_failed_evaluation_entry")
    after = util.source_snapshot(experiment)
    require(after["physical_model_sha256"]==before["physical_model_sha256"], "Continuous physical model changed")
    actual_cfg, binding = experiment._prepare_configuration(None)
    require(actual_cfg["detection_threshold"]==frozen["thresholds"] and binding["mode"]==STATUS,
            "Experimental entry did not bind the exact failed-validation frozen predictor")
    proof = {"schema_version":1, "status":"prepared_post_failure_experimental_evaluation",
        "prepared_at_utc":datetime.now(timezone.utc).isoformat(), "accepted_model":False,
        "is_validation_or_acceptance":False, "threshold_selection_performed":False,
        "calibration_entry_copy_sha256":sha(calibration_copy),
        "calibration_entry_matches_candidate":sha(calibration_copy)==candidate["entry_sha256"],
        "entry_before_sha256":hashlib.sha256(original_entry).hexdigest(),
        "entry_after_sha256":sha(entry_path), "experimental_profile_sha256":profile_hash,
        "frozen_spec_sha256":frozen_hash, "validation_record_sha256":failed_hash,
        "physical_model_before_sha256":before["physical_model_sha256"],
        "physical_model_after_sha256":after["physical_model_sha256"],
        "core_forward_base_dictionary_science_unchanged":True,
        "continuous_fit_or_standard_error_changes":False, "thresholds_changed":False,
        "no_seed_scenario_or_dataset_special_cases":True,
        "source_snapshot_before":before, "source_snapshot_after":after,
        "note":"This is not a two-literal publication proof. A new, explicitly failed experimental wrapper delegates the same inputs and frozen thresholds to the identical core. Original calibration entry bytes are separately preserved."}
    with record_path.open("xb") as stream:
        stream.write(json_bytes(proof))
    print(json.dumps({"experimental_profile":str(profile_path), "profile_sha256":profile_hash,
        "entry_sha256":sha(entry_path), "preparation_record":str(record_path),
        "status":STATUS, "accepted_model":False},indent=2))
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    return prepare(parser.parse_args().run_dir)


if __name__=="__main__":
    sys.exit(main())
