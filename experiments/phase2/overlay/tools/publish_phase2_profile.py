"""Publish the exact frozen Phase 2 empirical profile after a completed run.

No threshold is selected or adjusted here. The tool verifies raw cached counts
and scores against the completed record, preserves the failed descriptive CP95
scope, and changes only two entry-point publication string literals.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import sys
import tempfile

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PLACEHOLDER = "PHASE2_PROFILE_NOT_YET_PUBLISHED"
FROZEN_PLACEHOLDER = "PHASE2_THRESHOLDS_NOT_YET_FROZEN"
PUBLICATION_CONSTANTS = {"_EMPIRICAL_CONFIG_SHA256", "_FROZEN_SPEC_SHA256"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def encoded_json(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _timestamp(value):
    parsed = datetime.fromisoformat(value)
    require(parsed.tzinfo is not None, "Protocol timestamps must include a timezone")
    return parsed


def _normalised_entry_ast(source):
    tree = ast.parse(source.decode())
    seen = []
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets)==1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in PUBLICATION_CONSTANTS):
            require(isinstance(node.value, ast.Constant) and isinstance(node.value.value, str),
                    "Publication bindings must be simple string literals")
            seen.append(node.targets[0].id)
            node.value = ast.Constant(value="PUBLICATION_VALUE")
    require(sorted(seen)==sorted(PUBLICATION_CONSTANTS), "Expected exactly the two publication constants")
    return ast.dump(tree, include_attributes=False)


def patch_publication_literals(source, profile_sha256, frozen_sha256):
    """Patch token spans, keeping every other source byte unchanged."""
    tree = ast.parse(source.decode())
    lines = source.splitlines(keepends=True)
    changes, spans = {}, []
    values = {"_EMPIRICAL_CONFIG_SHA256": profile_sha256, "_FROZEN_SPEC_SHA256": frozen_sha256}
    placeholders = {"_EMPIRICAL_CONFIG_SHA256": PROFILE_PLACEHOLDER,
                    "_FROZEN_SPEC_SHA256": FROZEN_PLACEHOLDER}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets)==1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in PUBLICATION_CONSTANTS):
            continue
        name = node.targets[0].id
        require(name not in changes and isinstance(node.value, ast.Constant)
                and node.value.value==placeholders[name], "Entry is not in its unpublished placeholder state")
        first = sum(len(line) for line in lines[:node.value.lineno-1])+node.value.col_offset
        last = sum(len(line) for line in lines[:node.value.end_lineno-1])+node.value.end_col_offset
        spans.append((first, last, json.dumps(values[name]).encode()))
        changes[name] = {"before": node.value.value, "after": values[name]}
    require(set(changes)==PUBLICATION_CONSTANTS, "Missing or duplicate publication bindings")
    patched = source
    for first, last, replacement in sorted(spans, reverse=True):
        patched = patched[:first]+replacement+patched[last:]
    before_ast = _normalised_entry_ast(source)
    require(before_ast==_normalised_entry_ast(patched), "Entry changed beyond the two publication literals")
    return patched, {"status": "only_two_publication_literals_changed", "changed_constants": changes,
        "normalised_AST_sha256": hashlib.sha256(before_ast.encode()).hexdigest(),
        "all_other_entry_logic_unchanged": True}


def _atomic_entry_write(path, content, mode):
    descriptor, temporary = tempfile.mkstemp(prefix=".phase2-publication-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _run_folder(path):
    path = Path(path).resolve()
    if (path/"empirical_clean_null_only_candidate.json").is_file():
        return path
    if (path/"results/empirical_clean_null_only_candidate.json").is_file():
        return path/"results"
    raise FileNotFoundError("No passed empirical-only candidate exists in the supplied completed run")


def _cached_actual_validation(run, candidate, frozen, util):
    """Recompute actual frequencies and descriptive bounds without tuning."""
    elements = candidate["elements"]
    threshold = np.array([frozen["thresholds"][element] for element in elements], float)
    require(np.isfinite(threshold).all() and (threshold>=0).all(), "Invalid frozen threshold")
    with np.load(run/"raw_scores_and_absence.npz", allow_pickle=False) as saved:
        require(saved["elements"].astype(str).tolist()==elements, "Raw score element order mismatch")
        np.testing.assert_array_equal(saved["thresholds"], threshold)
        scores = {role: np.asarray(saved[role+"_raw_z"], float) for role in ("calibration", "validation")}
        absence = {role: np.asarray(saved[role+"_absent"], bool) for role in ("calibration", "validation")}
    require(candidate["target_fpr"]==frozen["target_fpr"]==.001, "This protocol requires the declared 0.001 target")
    require(candidate["confidence"]==frozen["confidence"]==.95, "Descriptive confidence level must be 95%")
    for role in ("calibration", "validation"):
        require(scores[role].shape==absence[role].shape
                ==(candidate["sample_counts"][role], len(elements)), "Raw cache shape/sample count mismatch")
        require(np.isfinite(scores[role]).all(), "Nonfinite cached detection scores")
        with np.load(run/role/"fits.npz", allow_pickle=False) as saved:
            require(saved["elements"].astype(str).tolist()==elements, "Fit element order mismatch")
            coefficient = np.asarray(saved["coef"], float)
            stderr = np.asarray(saved["stderr"], float)
            require(np.isfinite(coefficient).all() and (coefficient>=0).all()
                    and not np.isnan(stderr).any() and (stderr>0).all(), "Invalid cached fit values")
            fitted_scores = util.raw_scores({"coef":coefficient, "stderr":stderr})
            np.testing.assert_array_equal(fitted_scores, scores[role])
        with np.load(run/role/"inputs.npz", allow_pickle=False) as inputs:
            true_elements = inputs["elements"].astype(str).tolist()
            truth = np.asarray(inputs["present"], bool)
            require(util.grid_sha256(inputs["energy_keV"])==candidate["grid_sha256"], "Input grid mismatch")
            actual_absence = util.aligned_absence({"elements":true_elements, "present":truth}, elements)
            np.testing.assert_array_equal(actual_absence, absence[role])
    rows = candidate["validation"]["per_element"]
    require(set(rows)==set(elements), "Validation rows do not cover the reported elements")
    observed, upper = {}, {}
    minimum_cp = math.ceil(math.log(.05)/math.log1p(-.001))
    cp95_passed = True
    for j, element in enumerate(elements):
        n_cal = int(absence["calibration"][:, j].sum())
        n_val = int(absence["validation"][:, j].sum())
        require(n_cal>0 and n_val>0, "Every element requires positive absent calibration/validation counts")
        fp = int(np.count_nonzero(absence["validation"][:, j] & (scores["validation"][:, j]>threshold[j])))
        frequency = fp/n_val
        bound = 1.0 if fp==n_val else float(beta.ppf(.95, fp+1, n_val-fp))
        require(rows[element]["n_absent_calibration"]==n_cal
                and rows[element]["n_absent_validation"]==n_val
                and rows[element]["FP_validation"]==fp, "Recorded FP/sample counts differ from raw cached data")
        require(rows[element]["empirical_FPR_validation"]==frequency, "Recorded empirical frequency is inconsistent")
        require(np.isclose(rows[element]["one_sided_CP_upper"], bound, rtol=1e-12, atol=1e-15),
                "Recorded descriptive CP bound is inconsistent")
        require(frequency<=.001 and rows[element]["empirical_passed"] is True,
                "Observed per-element FPR did not meet the predeclared empirical target")
        cp95_passed &= n_val>=minimum_cp and bound<=.001
        observed[element], upper[element] = frequency, bound
        # Verification of the frozen calibration-only recipe, never a new
        # selection or a validation-dependent replacement.
        maximum = float(scores["calibration"][absence["calibration"][:, j], j].max())
        expected = np.nextafter(max(frozen["score_floor"], frozen["safety_factor"]*maximum), np.inf)
        require(threshold[j]==expected, "Threshold does not equal the predeclared calibration-only recipe")
    require(cp95_passed is False and candidate["confidence95_passed"] is False,
            "This empirical-only release must preserve its actual failed descriptive CP95 scope")
    return {"observed_max_FPR":max(observed.values()), "max_one_sided_CP_upper":max(upper.values())}


def publish(args):
    entry_path = args.entry.resolve()
    require(entry_path.parent==ROOT.resolve()/"src", "Only the current Phase 2 source tree may be modified")
    run = _run_folder(args.run_dir)
    candidate_path = run/"empirical_clean_null_only_candidate.json"
    frozen_path = run/"frozen_thresholds_unvalidated.json"
    start_path = run/"validation_start_spec.json"
    manifest = json.loads((run/"run_manifest.json").read_text())
    candidate = json.loads(candidate_path.read_text())
    frozen = json.loads(frozen_path.read_text())
    start = json.loads(start_path.read_text())
    require(manifest["status"]=="completed" and manifest["candidate_status"]=="empirical_clean_null_only",
            "Publication requires a completed passed empirical-only run")
    require(candidate["status"]=="empirical_clean_null_only"
            and candidate["validation_criterion"]==frozen["validation_criterion"]==start["validation_criterion"]=="empirical"
            and candidate["empirical_target_passed"] is True
            and candidate["is_validated_confidence_certificate"] is False,
            "Candidate is not a passed empirical-only profile")
    frozen_hash, validation_hash, start_hash = sha256(frozen_path), sha256(candidate_path), sha256(start_path)
    require((run/"frozen_thresholds_unvalidated.sha256").read_text().strip()==frozen_hash,
            "Frozen specification sidecar hash mismatch")
    require(frozen_hash==candidate["frozen_spec_sha256"]==start["frozen_spec_sha256"], "Frozen specification hash mismatch")
    require(start_hash==candidate["validation_start_spec_sha256"]==manifest["validation_start_spec_sha256"],
            "Validation-start specification hash mismatch")
    require(frozen["status"]=="frozen_unvalidated" and frozen["validation_scores_or_truth_read"] is False
            and start["validation_scores_or_truth_read"] is False
            and candidate["validation_scores_or_truth_read"] is True, "Protocol stage semantics are inconsistent")
    require(_timestamp(frozen["frozen_at_utc"])<=_timestamp(start["started_utc"]),
            "Threshold freeze did not precede validation data generation")
    require(candidate["validation_started_utc"]==manifest["validation_started_utc"]==start["started_utc"],
            "Validation-start timestamps differ")
    require(candidate["thresholds"]==frozen["thresholds"] and candidate["elements"]==frozen["elements"],
            "Publication cannot change the frozen threshold map")
    require(candidate["threshold_rule"]==frozen["threshold_rule"], "Threshold recipe changed after freezing")
    for key in ("score_floor", "safety_factor", "target_fpr", "confidence", "distribution"):
        require(candidate[key]==frozen[key]==start[key], f"Declared validation protocol changed: {key}")
    require(candidate["seeds"]==frozen["seeds"]==start["seeds"]
            and candidate["sample_counts"]==frozen["sample_counts"]==start["sample_counts"],
            "Independent data protocol changed after threshold freeze")
    require(candidate["seeds"]["calibration"]!=candidate["seeds"]["validation"], "Validation seed is not independent")
    for field in ("source_unchanged", "dictionary_unchanged", "all_scores_finite", "all_fit_values_valid"):
        require(candidate["validation"][field] is True, f"Candidate binding/fit check failed: {field}")
    entry_bytes = entry_path.read_bytes()
    before_hash = hashlib.sha256(entry_bytes).hexdigest()
    require(before_hash==candidate["entry_sha256"], "Entry bytes changed since calibration")
    util = load_module(ROOT/"tools/evaluate_development.py", "_cse7752_phase2_publication_util")
    entry = load_module(entry_path, "_cse7752_phase2_entry_before_publication")
    destination = args.out.resolve() if args.out else ROOT/"configs/phase2_frozen_empirical.json"
    require(destination==Path(entry._EMPIRICAL_CONFIG_PATH).resolve()
            ==ROOT.resolve()/"configs/phase2_frozen_empirical.json", "Output must equal the entry's Phase 2 profile path")
    publication_record = run/"profile_publication.json"
    require(not destination.exists() and not publication_record.exists(), "Refusing to overwrite an existing publication")
    current = util.source_snapshot(entry)
    for key in ("entry_sha256", "core_sha256", "forward_sha256", "base_forward_sha256",
                "physical_model_sha256", "generator_sha256", "generation_dictionary_sha256"):
        require(current[key]==candidate[key]==frozen[key]==start[key], f"Source binding mismatch: {key}")
    require(Path(entry._CORE_PATH).name=="poisson_decomp_phase2_core.py", "Entry does not dispatch to the Phase 2 core")
    for record in (frozen, start, manifest):
        require(record["config_sha256"]==candidate["config_sha256"]
                and record["dictionary_sha256"]==candidate["dictionary_sha256"], "Scientific configuration changed during the run")
    default_cfg = entry._effective_config(None)
    pipeline, config_hash = entry.configuration_fingerprint(default_cfg)
    require(config_hash==candidate["config_sha256"] and pipeline==candidate["pipeline_config"],
            "Entry default science differs from the calibrated science")
    require(util.file_sha256(default_cfg["dictionary_path"])==candidate["dictionary_sha256"],
            "Entry default dictionary differs from calibration")
    summary = _cached_actual_validation(run, candidate, frozen, util)
    profile = {"schema_version":1, "status":"empirical_clean_null_only",
        "confidence95_passed":False, "is_validated_confidence_certificate":False,
        "validation_criterion":"empirical", "validation_status":candidate["status"],
        "empirical_target_passed":True, **summary,
        **{key:candidate[key] for key in ("config_sha256", "core_sha256", "forward_sha256",
            "base_forward_sha256", "physical_model_sha256", "dictionary_sha256", "grid_sha256",
            "pipeline_config", "distribution", "seeds", "sample_counts", "elements", "thresholds",
            "threshold_rule", "score_floor", "safety_factor", "target_fpr", "confidence", "validation")},
        "frozen_spec_sha256":frozen_hash, "validation_record_sha256":validation_hash,
        "validation_start_spec_sha256":start_hash, "frozen_at_utc":frozen["frozen_at_utc"],
        "validation_started_utc":start["started_utc"], "entry_sha256_at_calibration":before_hash,
        "thresholds_changed_at_publication":False,
        "claim_scope":"Observed per-element frequencies on the declared independent clean-null validation sample only. CP95 bounds are descriptive and do not pass the 0.001 bound criterion. No population-FPR, simultaneous, perturbed-spectrum, real-data or concentration guarantee."}
    profile_bytes = encoded_json(profile)
    profile_hash = hashlib.sha256(profile_bytes).hexdigest()
    patched, ast_proof = patch_publication_literals(entry_bytes, profile_hash, frozen_hash)
    after_hash = hashlib.sha256(patched).hexdigest()
    require(util.source_snapshot(entry)==current and entry_path.read_bytes()==entry_bytes,
            "Model source changed during publication checks")
    destination.parent.mkdir(parents=True, exist_ok=True)
    profile_created = entry_changed = record_created = False
    mode = stat.S_IMODE(entry_path.stat().st_mode)
    try:
        with destination.open("xb") as stream:
            profile_created = True
            stream.write(profile_bytes)
        require(entry_path.read_bytes()==entry_bytes, "Entry changed before publication replacement")
        _atomic_entry_write(entry_path, patched, mode)
        entry_changed = True
        published = load_module(entry_path, "_cse7752_phase2_entry_after_publication")
        after = util.source_snapshot(published)
        require(after["physical_model_sha256"]==current["physical_model_sha256"], "Physical model changed at publication")
        bound_cfg, binding = published._prepare_configuration(None)
        require(bound_cfg["detection_threshold"]==frozen["thresholds"]
                and binding["mode"]=="empirical_clean_null_only", "Published entry did not bind the exact frozen map")
        record = {"schema_version":1, "status":"published_empirical_only_profile",
            "published_at_utc":datetime.now(timezone.utc).isoformat(),
            "entry_before_sha256":before_hash, "entry_after_sha256":after_hash,
            "profile_sha256":profile_hash, "frozen_spec_sha256":frozen_hash,
            "validation_record_sha256":validation_hash, "validation_start_spec_sha256":start_hash,
            "raw_scores_sha256":sha256(run/"raw_scores_and_absence.npz"),
            "physical_model_before_sha256":current["physical_model_sha256"],
            "physical_model_after_sha256":after["physical_model_sha256"],
            "physical_model_unchanged":True, "thresholds_changed":False,
            "entry_literal_AST_proof":ast_proof, "source_snapshot_before":current,
            "source_snapshot_after":after, "profile_path":str(destination), "entry_path":str(entry_path)}
        with publication_record.open("xb") as stream:
            record_created = True
            stream.write(encoded_json(record))
    except BaseException:
        if entry_changed:
            if sha256(entry_path)!=after_hash:
                raise RuntimeError("Concurrent entry edit prevents safe publication rollback; profile retained for review")
            _atomic_entry_write(entry_path, entry_bytes, mode)
        if profile_created:
            destination.unlink(missing_ok=True)
        if record_created:
            publication_record.unlink(missing_ok=True)
        raise
    print(json.dumps({"profile":str(destination), "profile_sha256":profile_hash,
                      "entry_after_sha256":after_hash, "publication_record":str(publication_record)}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Must equal configs/phase2_frozen_empirical.json")
    parser.add_argument("--entry", type=Path, default=ROOT/"src/poisson_decomp.py")
    return publish(parser.parse_args())


if __name__=="__main__":
    sys.exit(main())
