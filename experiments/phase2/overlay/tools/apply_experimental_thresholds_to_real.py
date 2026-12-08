#!/usr/bin/env python3
"""Apply the original failed Phase 2 threshold map for explicit evaluation only.

Only `present` changes. This does not perform fitting, an uncertainty correction,
calibration or confidence validation. Real detections remain provisional.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = (("nist-1640a-restr.csv", 9, True), ("nist-1643f-restr.csv", 9, True),
            ("train_raw.csv", 138, False))
SCIENCE_EXCLUDED = {"dictionary_path", "workers", "return_fitted", "detection_threshold", "calibration_path"}
MODEL_FIELDS = {"solver_core": ("core_sha256", "src/poisson_decomp_phase2_core.py"),
                "response_extension": ("forward_sha256", "src/forward_model_phase2.py"),
                "forward_model": ("base_forward_sha256", "src/forward_model.py")}
INTERPRETATION = {
    "method": "Experimental threshold-only evaluation of the SAME frozen predictor after empirical validation failed; no refit or changed standard errors.",
    "qualification": "failed_empirical; evaluation_only; not an accepted model or a validated confidence certificate.",
    "decision_timing": "The decision to evaluate this fixed predictor is explicit and post-failure; thresholds, samples, seeds and physical model were not tuned to pass.",
    "real_presence": "Provisional: real composition is unknown; failed clean-null validation provides no real-data or population-FPR guarantee.",
    "Ga": "Ga checks the internal standard only, not all components or concentrations.",
    "coefficient_unit": "Retained-window net counts, not ppm; no concentration guarantee.",
    "entry_binding": "The original calibrated entry is preserved by exact SHA; current experimental entry is recorded separately. No two-literal publication equivalence is claimed.",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _recording_evaluator(repo, expected_sha256):
    """Locate the exact recorded implementation, including its preserved copy.

    Later metadata-only support for an experimental entry must not erase the
    source used for the original real fits or silently substitute another file.
    """
    for name in ("evaluate_real.py", "evaluate_real_calibration.py"):
        path = Path(repo) / "tools" / name
        if path.is_file() and sha256(path) == expected_sha256:
            return path
    raise ValueError("Real-cache recording implementation changed; no exact preserved source is available")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def array_identity(value):
    value = np.asarray(value)
    return {"dtype": value.dtype.str, "shape": list(value.shape),
            "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest()}


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _resource(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path), "size_bytes": path.stat().st_size}


def validate_failed_protocol(frozen, candidate, frozen_sha):
    """Inspect final JSON summaries only; never read calibration arrays or truth."""
    require(frozen.get("status") == "frozen_unvalidated"
            and frozen.get("validation_scores_or_truth_read") is False,
            "The calibration-only pre-validation freeze stage is not preserved")
    require(candidate.get("status") == "failed_empirical_candidate"
            and candidate.get("empirical_target_passed") is False,
            "This tool requires an actually failed empirical candidate")
    require(candidate.get("validation_scores_or_truth_read") is True
            and candidate.get("validation_criterion") == "empirical"
            and candidate.get("confidence95_passed") is False
            and candidate.get("is_validated_confidence_certificate") is False
            and candidate.get("default_certificate_written") is False,
            "Final failed candidate qualification is incomplete or claims acceptance")
    require(candidate["frozen_spec_sha256"] == frozen_sha, "Failed record does not bind these frozen bytes")
    identical = ("thresholds", "elements", "threshold_rule", "score_floor", "safety_factor", "target_fpr",
                 "config_sha256", "pipeline_config", "dictionary_sha256", "entry_sha256", "solver_sha256",
                 "core_sha256", "forward_sha256", "base_forward_sha256", "physical_model_sha256",
                 "phase2_core_sha256", "phase2_forward_sha256", "grid_sha256", "sample_counts", "seeds",
                 "generation_dictionary_sha256", "generator_sha256", "input_config_sha256", "validation_criterion")
    for field in identical:
        require(candidate[field] == frozen[field], "Protocol changed after the calibration freeze: " + field)
    require(candidate["entry_sha256"] == candidate["solver_sha256"], "Original entry aliases differ")
    elements, thresholds = frozen["elements"], frozen["thresholds"]
    require(len(elements) == len(set(elements)) and set(elements) == set(thresholds), "Incomplete frozen threshold map")
    require(np.isfinite(list(thresholds.values())).all() and min(thresholds.values()) >= 0,
            "Invalid frozen thresholds")
    target = candidate["target_fpr"]
    require(isinstance(target, (int, float)) and 0 < target < 1, "Invalid empirical target")
    validation = candidate["validation"]
    require(all(validation.get(key) is True for key in
                ("source_unchanged", "dictionary_unchanged", "all_scores_finite", "all_fit_values_valid")),
            "Failed experiment also has source or fit-integrity failures")
    require(set(validation["per_element"]) == set(elements), "Incomplete final validation summaries")
    failed = {}
    for element, row in validation["per_element"].items():
        fp, n = row["FP_validation"], row["n_absent_validation"]
        require(type(fp) is int and type(n) is int and n > 0 and 0 <= fp <= n,
                "Invalid validation counts for " + element)
        rate = fp / n
        require(row["empirical_FPR_validation"] == rate, "Reported empirical rate differs from counts for " + element)
        passed = rate <= target
        require(row.get("empirical_passed") is passed and row.get("passed") is passed,
                "Empirical pass flag disagrees with exact comparison for " + element)
        if not passed:
            failed[element] = {"false_positives": fp, "n_absent": n, "empirical_FPR": rate,
                               "target_fpr": target, "passed": False}
    require(bool(failed), "Candidate has no empirical failure; do not relabel a passed result")
    return failed


def _protocol_checks(repo, root, frozen_path, candidate_path, summary):
    frozen, candidate = json.loads(frozen_path.read_text()), json.loads(candidate_path.read_text())
    failed = validate_failed_protocol(frozen, candidate, sha256(frozen_path))
    start_path, manifest_path = candidate_path.parent / "validation_start_spec.json", candidate_path.parent / "run_manifest.json"
    start, manifest = json.loads(start_path.read_text()), json.loads(manifest_path.read_text())
    require(sha256(start_path) == candidate["validation_start_spec_sha256"], "Validation-start digest differs")
    require(start.get("status") == "validation_start" and start.get("validation_scores_or_truth_read") is False
            and start["frozen_spec_sha256"] == sha256(frozen_path), "Validation did not begin from this frozen stage")
    require(manifest.get("status") == "completed" and manifest.get("candidate_status") == candidate["status"]
            and manifest.get("candidate_file") == candidate_path.name, "Calibration run is not completed with this failed candidate")
    for field in ("config_sha256", "pipeline_config", "dictionary_sha256", "entry_sha256", "core_sha256",
                  "forward_sha256", "base_forward_sha256", "physical_model_sha256", "sample_counts", "seeds",
                  "score_floor", "safety_factor", "target_fpr", "validation_criterion"):
        require(candidate[field] == start[field] == manifest[field], "Completed protocol binding differs: " + field)
    # The start record binds the complete recipe via frozen_spec_sha256 and
    # the manifest binds that start record; neither schema repeats its text.
    require(manifest["validation_start_spec_sha256"] == sha256(start_path), "Completed run validation-start binding differs")
    resources = {"frozen_spec": _resource(frozen_path), "failed_candidate": _resource(candidate_path),
                 "validation_start": _resource(start_path), "calibration_manifest": _resource(manifest_path)}
    old_entry = Path(summary["sources"]["solver"]["path"])
    entry_copy = repo / "src/poisson_decomp_calibration_entry.py"
    # A restored archive need not retain the original machine's absolute path.
    # The preserved copy is acceptable only under the same exact source hash.
    if not old_entry.exists():
        old_entry = entry_copy
    require(sha256(old_entry) == summary["sources"]["solver"]["sha256"] == candidate["entry_sha256"],
            "Original real-fit entry differs from the exact calibration entry")
    resources["original_calibration_entry"] = _resource(old_entry)
    if entry_copy.exists():
        require(sha256(entry_copy) == candidate["entry_sha256"], "Experimental preserved calibration-entry copy differs")
        resources["preserved_calibration_entry"] = _resource(entry_copy)
    resources["experimental_entry_record_only"] = _resource(repo / "src/poisson_decomp.py")
    physical = {}
    for source_name, (field, relative) in MODEL_FIELDS.items():
        path = repo / relative
        current_hash = sha256(path)
        require(current_hash == candidate[field] == summary["sources"][source_name]["sha256"],
                "Changed physical component: " + source_name)
        resources[source_name] = _resource(path)
        physical[field] = current_hash
    require(_json_hash(physical) == candidate["physical_model_sha256"], "Physical-model digest differs")
    for alias, field in (("phase2_core_sha256", "core_sha256"), ("phase2_forward_sha256", "forward_sha256")):
        require(candidate[alias] == candidate[field], "Physical-source aliases differ")
    return frozen, candidate, failed, resources


def _bind_experimental_profile(repo, frozen, candidate, resources, profile_path=None, preparation_path=None):
    """Bind an optional prepared evaluation profile; it never grants acceptance."""
    path = Path(profile_path).resolve() if profile_path else repo / "configs/phase2_frozen_experimental.json"
    if not path.exists():
        require(profile_path is None and preparation_path is None, "Explicit experimental profile does not exist")
        return None
    profile = json.loads(path.read_text())
    require(profile.get("status") == "experimental_frozen_thresholds_failed_validation"
            and profile.get("empirical_target_passed") is False and profile.get("accepted_model") is False
            and profile.get("confidence95_passed") is False and profile.get("is_validated_confidence_certificate") is False,
            "Experimental profile falsely claims empirical acceptance or confidence qualification")
    for field in ("thresholds", "pipeline_config", "config_sha256", "dictionary_sha256", "core_sha256", "forward_sha256",
                  "base_forward_sha256", "physical_model_sha256", "threshold_rule", "score_floor", "safety_factor",
                  "target_fpr", "sample_counts", "seeds", "validation_criterion"):
        require(profile[field] == candidate[field], "Experimental profile changed frozen predictor: " + field)
    require(profile["frozen_spec_sha256"] == resources["frozen_spec"]["sha256"]
            and profile["validation_record_sha256"] == resources["failed_candidate"]["sha256"]
            and profile["validation_start_spec_sha256"] == resources["validation_start"]["sha256"]
            and profile["calibration_entry_sha256"] == candidate["entry_sha256"], "Experimental profile evidence hash differs")
    resources["experimental_profile"] = _resource(path)
    failed = {element: row for element, row in candidate["validation"]["per_element"].items()
              if row["empirical_passed"] is False}
    require(profile["failed_validation_elements"] == failed
            and profile.get("thresholds_changed") is False and profile.get("post_failure_evaluation_decision") is True,
            "Experimental profile loses the failed qualification or changes thresholds")
    evidence_names = {"failed_validation": "failed_candidate", "frozen": "frozen_spec",
                      "run_manifest": "calibration_manifest", "validation_start": "validation_start"}
    require(set(profile["evidence"]) == set(evidence_names), "Experimental evidence map is incomplete")
    for name, record in profile["evidence"].items():
        copy = (repo / record["path"]).resolve()
        require(copy.is_relative_to(repo) and sha256(copy) == record["sha256"]
                == resources[evidence_names[name]]["sha256"], "Prepared evidence copy differs: " + name)
        resources["prepared_evidence_" + name] = _resource(copy)
    preparation = Path(preparation_path).resolve() if preparation_path else repo / "configs/phase2_failed_evaluation_preparation.json"
    record = json.loads(preparation.read_text())
    require(record.get("status") == "prepared_post_failure_experimental_evaluation"
            and record.get("accepted_model") is False and record.get("is_validation_or_acceptance") is False
            and record.get("threshold_selection_performed") is False and record.get("thresholds_changed") is False
            and record.get("continuous_fit_or_standard_error_changes") is False
            and record.get("core_forward_base_dictionary_science_unchanged") is True,
            "Preparation record does not preserve explicit failed experimental scope")
    require(record["experimental_profile_sha256"] == sha256(path)
            and record["entry_after_sha256"] == resources["experimental_entry_record_only"]["sha256"]
            and record["entry_before_sha256"] == record["calibration_entry_copy_sha256"] == candidate["entry_sha256"]
            and record["frozen_spec_sha256"] == resources["frozen_spec"]["sha256"]
            and record["validation_record_sha256"] == resources["failed_candidate"]["sha256"]
            and record["physical_model_before_sha256"] == record["physical_model_after_sha256"] == candidate["physical_model_sha256"],
            "Preparation source/profile/evidence hashes differ")
    for stage in ("source_snapshot_before", "source_snapshot_after"):
        for field in ("core_sha256", "forward_sha256", "base_forward_sha256", "physical_model_sha256"):
            require(record[stage][field] == candidate[field], "Preparation physical snapshot differs: " + field)
    resources["experimental_preparation_record"] = _resource(preparation)
    return resources["experimental_profile"]


def threshold_vector(profile, elements):
    require(len(elements) == len(set(elements)), "Real element ordering contains duplicates")
    require(set(elements) <= set(profile["thresholds"]), "Profile does not cover every real-cache element")
    return np.array([profile["thresholds"][name] for name in elements], float)


def threshold_arrays(arrays, thresholds):
    require("present_uncalibrated" not in arrays and "thresholds" not in arrays,
            "Use the original uncalibrated real cache, not an already rethresholded output")
    coefficient, stderr = np.asarray(arrays["coef"], float), np.asarray(arrays["stderr"], float)
    require(coefficient.ndim == 2 and stderr.shape == coefficient.shape,
            "Coefficient and standard-error shapes differ")
    require(np.isfinite(coefficient).all() and np.all(coefficient >= 0)
            and not np.isnan(stderr).any() and np.all(stderr > 0), "Invalid cached coefficients or SE")
    score = np.divide(coefficient, stderr, out=np.zeros_like(coefficient),
                      where=np.isfinite(stderr) & (stderr > 0))
    require(array_identity(score) == array_identity(arrays["raw_z"]),
            "Cached raw_z does not exactly recompute from the unchanged coefficient/SE")
    require(arrays["present"].shape == coefficient.shape and arrays["present"].dtype == np.dtype(bool),
            "Cached presence is not a matching boolean array")
    require(thresholds.shape == (coefficient.shape[1],), "Threshold vector shape differs from real elements")
    output = dict(arrays)
    output["present_uncalibrated"] = arrays["present"].copy()
    output["present"] = arrays["raw_z"] > thresholds[None, :]
    output["thresholds"] = thresholds
    for name in arrays:
        if name != "present":
            require(array_identity(output[name]) == array_identity(arrays[name]), "Continuous array changed: " + name)
    return output


def _cache_root(path):
    path = Path(path).resolve()
    if (path / "summary.json").is_file():
        return path
    if (path / "results/summary.json").is_file():
        return path / "results"
    raise FileNotFoundError("No evaluate_real summary exists in the supplied result/run root")


def _check_science(summary, config, profile, core_path):
    pipeline = {key: value for key, value in config.items() if key not in SCIENCE_EXCLUDED}
    require(pipeline == summary["scientific_config"] == profile["pipeline_config"], "Real/frozen scientific configuration differs")
    require(_json_hash(pipeline) == summary["scientific_config_sha256"] == profile["config_sha256"], "Scientific configuration fingerprint differs")
    # Check the frozen current defaults statically, without a model import or JIT.
    assignment = next((node for node in ast.parse(core_path.read_text()).body
                       if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DEFAULT_CONFIG" for t in node.targets)), None)
    require(assignment is not None and isinstance(assignment.value, ast.Dict), "Cannot inspect current core DEFAULT_CONFIG")
    nodes = {ast.literal_eval(key): value for key, value in zip(assignment.value.keys, assignment.value.values)}
    current = {key: ast.literal_eval(nodes[key]) for key in pipeline}
    require(current == pipeline, "Current core scientific defaults differ from frozen/calibrated science")


def _representative_rows(rows):
    selected, seen = [], set()
    for index, row in enumerate(rows):
        key = str(row.get("sample", row.get("sample_id", index)))
        if key not in seen:
            selected.append(index)
            seen.add(key)
        if len(selected) == 3:
            break
    return selected


def _plots(arrays, rows, selected, directory, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    energy, observed, fitted = arrays["energy_keV"], arrays["observed"], arrays["fitted"]
    residual = arrays["signed_deviance_residual"]
    directory.mkdir(exist_ok=False)
    for index in selected:
        sample = rows[index].get("sample", rows[index].get("sample_id", index))
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
        axes[0].plot(energy, observed[index], color="black", lw=.8, label="Observed raw counts")
        axes[0].plot(energy, fitted[index], color="#b5743d", lw=.9, label="Cached fitted mean (unchanged)")
        axes[0].set(title=f"{name} | row {index} | sample {sample}", ylabel="Counts per channel")
        axes[0].legend(fontsize=8)
        axes[1].plot(energy, residual[index], color="#234b68", lw=.8)
        axes[1].axhline(0, color="0.5", lw=.6)
        axes[1].set(xlabel="Energy (keV)", ylabel="Signed deviance\nresidual")
        for axis in axes:
            axis.grid(alpha=.15)
        fig.text(.01, .012, "EXPERIMENTAL: failed null validation; threshold-only, no refit. Real detections provisional; no FPR/ppm guarantee.", fontsize=8)
        fig.tight_layout(rect=(0, .04, 1, 1))
        fig.savefig(directory / f"row_{index:04d}.png", dpi=150)
        plt.close(fig)


def apply_thresholds(input_path, frozen_path, candidate_path, out, *, repo=ROOT,
                     experimental_profile=None, preparation_record=None):
    repo, out = Path(repo).resolve(), Path(out).resolve()
    frozen_path, candidate_path = Path(frozen_path).resolve(), Path(candidate_path).resolve()
    root = _cache_root(input_path)
    require(not out.exists() and not out.is_relative_to(root), "Output must be new and outside the source cache")
    old_summary = json.loads((root / "summary.json").read_text())
    require(old_summary.get("status") == "completed", "Input real run is incomplete or already postprocessed")
    require(set(old_summary["datasets"]) == {name for name, _, _ in DATASETS}, "Input does not contain the complete three real cohorts")
    config = json.loads((root / "configuration_effective.json").read_text())
    require(_json_hash(config) == old_summary["config_effective_sha256"], "Input effective configuration checksum differs")
    require(config.get("detection_threshold") is not None and config.get("calibration_path") is None,
            "Expected the original explicitly thresholded, uncalibrated real cache")
    frozen, candidate, failed_elements, resources = _protocol_checks(repo, root, frozen_path, candidate_path, old_summary)
    _check_science(old_summary, config, frozen, repo / "src/poisson_decomp_phase2_core.py")
    experimental_profile = _bind_experimental_profile(repo, frozen, candidate, resources,
                                                       experimental_profile, preparation_record)
    old_repo = Path(old_summary["sources"]["solver"]["path"]).parents[1]
    dictionary = repo / Path(old_summary["sources"]["dictionary"]["path"]).relative_to(old_repo)
    require(sha256(dictionary) == old_summary["sources"]["dictionary"]["sha256"] == frozen["dictionary_sha256"], "Dictionary bytes differ")
    resources.update(dictionary=_resource(dictionary), input_summary=_resource(root / "summary.json"),
                     input_configuration=_resource(root / "configuration_effective.json"),
                     input_requested_configuration=_resource(root / "configuration_input.json"),
                     application_tool=_resource(__file__))
    require(resources["input_requested_configuration"]["sha256"] == old_summary["config_input_sha256"], "Input requested configuration checksum differs")
    evaluator = _recording_evaluator(repo, old_summary["sources"]["evaluation_script"]["sha256"])
    resources["real_evaluator"] = _resource(evaluator)
    qualification = {"qualification": "failed_empirical", "empirical_target_passed": False,
        "evaluation_only": True, "accepted_model": False, "confidence95_passed": False,
        "is_validated_confidence_certificate": False, "failed_validation_elements": failed_elements,
        "calibration_validation_status": candidate["status"], "thresholds_changed": False}
    binding = {"physical_model_sha256": frozen["physical_model_sha256"],
               "frozen_spec_sha256": resources["frozen_spec"]["sha256"],
               "failed_candidate_sha256": resources["failed_candidate"]["sha256"],
               "threshold_recipe_sha256": _json_hash({key: frozen[key] for key in
                   ("threshold_rule", "score_floor", "safety_factor", "target_fpr")})}
    started = time.perf_counter()
    summary = {"status": "running", "method": "experimental_threshold_only_postprocessing", **qualification, **binding,
        "started_utc": datetime.now(timezone.utc).isoformat(), "command_argv": sys.argv,
        "python": sys.version, "python_executable": sys.executable, "interpretation": INTERPRETATION,
        "continuous_fits_refitted": False, "stderr_changed": False, "calibration_or_validation_raw_arrays_read": False,
        "input_cache": str(root), "sources_and_inputs": resources, "scientific_config_sha256": frozen["config_sha256"],
        "experimental_profile_reference": experimental_profile, "datasets": {}}
    out.mkdir(parents=True, exist_ok=False)
    snapshots = out / "protocol_snapshots"
    sources = out / "source_snapshots"
    snapshots.mkdir()
    sources.mkdir()
    for name in ("frozen_spec", "failed_candidate", "validation_start", "calibration_manifest", "experimental_profile", "experimental_preparation_record"):
        if name in resources:
            shutil.copyfile(resources[name]["path"], snapshots / (name + ".json"))
    for name in ("original_calibration_entry", "preserved_calibration_entry", "experimental_entry_record_only",
                 "solver_core", "response_extension", "forward_model", "application_tool", "real_evaluator", "dictionary"):
        if name in resources:
            original = Path(resources[name]["path"])
            destination = sources / (name + original.suffix)
            shutil.copyfile(original, destination)
            require(sha256(destination) == resources[name]["sha256"], "Copied source snapshot differs: " + name)
    for original, renamed in (("summary.json", "continuous_fit_summary.json"),
                              ("configuration_effective.json", "continuous_fit_configuration.json"),
                              ("configuration_input.json", "continuous_fit_requested_configuration.json")):
        shutil.copyfile(root / original, out / renamed)
    write_json(out / "thresholding_configuration.json", {**qualification, "thresholds": frozen["thresholds"],
        "comparison": "unchanged_raw_z > exact_original_frozen_element_threshold",
        "frozen_spec_sha256": resources["frozen_spec"]["sha256"], "failed_candidate_sha256": resources["failed_candidate"]["sha256"],
        "scientific_config_sha256": frozen["config_sha256"], "continuous_fits_refitted": False, "stderr_changed": False})
    write_json(out / "summary.json", summary)
    try:
        for filename, n, plot in DATASETS:
            directory = root / Path(filename).stem
            names = ["fit_arrays.npz", "input_snapshot.npz", "nuisance.json", "rows.json", "metadata.json", "solver_metadata.json"]
            cache_resources = {name: _resource(directory / name) for name in names}
            resources.update({Path(filename).stem + "/" + name: record for name, record in cache_resources.items()})
            require(old_summary["datasets"][filename]["n"] == n, "Input summary cohort is incomplete")
            require(cache_resources["fit_arrays.npz"]["sha256"] == old_summary["datasets"][filename]["fit_arrays_sha256"], "Cached fit-array checksum differs")
            metadata = json.loads((directory / "metadata.json").read_text())
            require(metadata["n"] == n and metadata["scientific_config_sha256"] == frozen["config_sha256"], "Dataset cohort/config binding differs")
            require(metadata["sources"] == old_summary["sources"] and metadata["config_effective_sha256"] == old_summary["config_effective_sha256"], "Dataset source/config differs from complete run")
            raw_csv = repo / "data/txrf-real-world" / filename
            require(sha256(raw_csv) == metadata["source_sha256"], "Original raw input CSV differs")
            resources[filename] = _resource(raw_csv)
            with np.load(directory / "fit_arrays.npz", allow_pickle=False) as saved:
                arrays = {key: np.array(saved[key], copy=True) for key in saved.files}
            needed = {"coef", "stderr", "raw_z", "present", "observed", "fitted", "energy_keV", "elements", "deviance", "dof", "signed_deviance_residual"}
            require(needed <= set(arrays), "Saved real arrays are incomplete")
            require(arrays["coef"].shape[0] == n and arrays["fitted"].shape == arrays["observed"].shape
                    and arrays["fitted"].shape[0] == n and arrays["energy_keV"].shape == (arrays["observed"].shape[1],), "Incomplete real cohort or invalid shapes")
            require(arrays["deviance"].shape == arrays["dof"].shape == (n,)
                    and np.isfinite(arrays["deviance"]).all() and np.isfinite(arrays["dof"]).all()
                    and np.all(arrays["dof"] > 0), "Invalid real deviance/dof")
            elements = arrays["elements"].astype(str).tolist()
            require(arrays["coef"].shape[1] == len(elements), "Real element count differs")
            corrected = threshold_arrays(arrays, threshold_vector(frozen, elements))
            with np.load(directory / "input_snapshot.npz", allow_pickle=False) as original:
                for name in ("observed", "energy_keV"):
                    require(array_identity(arrays[name]) == array_identity(original[name]), "Input snapshot differs: " + name)
            rows, nuisance = json.loads((directory / "rows.json").read_text()), json.loads((directory / "nuisance.json").read_text())
            require(len(rows) == len(nuisance) == n, "Incomplete row/nuisance metadata")
            selected = _representative_rows(rows) if plot else []
            require(not plot or selected == [0, 3, 6], "NIST original distinct-sample ordering is not 0/3/6")
            destination = out / Path(filename).stem
            destination.mkdir(exist_ok=False)
            with (destination / "fit_arrays.npz").open("xb") as stream:
                np.savez_compressed(stream, **corrected)
            with np.load(destination / "fit_arrays.npz", allow_pickle=False) as saved:
                invariants = {key: array_identity(arrays[key]) == array_identity(saved[key]) for key in arrays if key != "present"}
                require(all(invariants.values()), "Saved standard errors or other continuous arrays changed")
                require(array_identity(saved["present_uncalibrated"]) == array_identity(arrays["present"]), "Old presence was not preserved")
            for name in ("input_snapshot.npz", "nuisance.json", "rows.json"):
                shutil.copyfile(directory / name, destination / name)
                require(sha256(destination / name) == cache_resources[name]["sha256"], "Copied raw/nuisance resource changed")
            shutil.copyfile(raw_csv, destination / "source_raw.csv")
            require(sha256(destination / "source_raw.csv") == resources[filename]["sha256"], "Copied raw input CSV differs")
            for name, renamed in [("fit_arrays.npz", "fit_arrays_uncalibrated.npz"),
                                  ("metadata.json", "metadata_uncalibrated.json"), ("solver_metadata.json", "solver_metadata_uncalibrated.json")]:
                shutil.copyfile(directory / name, destination / renamed)
                require(sha256(destination / renamed) == cache_resources[name]["sha256"], "Copied original cache resource changed")
            grid_hash = hashlib.sha256(np.asarray(arrays["energy_keV"], dtype="<f8").tobytes()).hexdigest()
            require(grid_hash == metadata["energy_sha256"], "Cached real energy hash differs")
            present = corrected["present"]
            revised = {**metadata, **qualification, "method": "experimental_threshold_only_postprocessing",
                "continuous_fits_refitted": False, "stderr_changed": False, "continuous_arrays_unchanged": invariants,
                "nuisance_bytes_unchanged": True, "raw_z_recomputes_exactly": True,
                "median_n_detected_per_spectrum": float(np.median(present.sum(axis=1))),
                "Ga_detect_rate": float(present[:, elements.index("Ga")].mean()) if "Ga" in elements else 0.,
                "presence_status": "provisional_real_data_detection", "interpretation": INTERPRETATION,
                "solver_calibration_status": "experimental_failed_empirical", "calibration_grid_matches": grid_hash == frozen["grid_sha256"],
                "frozen_spec_sha256": resources["frozen_spec"]["sha256"], "failed_candidate_sha256": resources["failed_candidate"]["sha256"],
                "cache_resources": cache_resources, "plot_rows": selected,
                "runtime_scope": "fit_wall_seconds is the original cached continuous fit; threshold postprocessing performs no fit",
                "fit_arrays_sha256": sha256(destination / "fit_arrays.npz")}
            write_json(destination / "metadata.json", revised)
            write_json(destination / "solver_metadata.json", {**qualification, "method": "experimental_threshold_only_postprocessing",
                "continuous_fits_refitted": False, "stderr_changed": False, "calibration_grid_matches": revised["calibration_grid_matches"],
                "mean_fit_source_metadata": "solver_metadata_uncalibrated.json", "interpretation": INTERPRETATION})
            if plot:
                _plots(arrays, rows, selected, destination / "plots", Path(filename).stem)
            summary["datasets"][filename] = revised
            write_json(out / "summary.json", summary)
            print(json.dumps({"dataset": filename, "n": n, "median_D_per_dof": revised["median_deviance_per_dof"],
                "median_n_detected": revised["median_n_detected_per_spectrum"], "Ga_detect_rate": revised["Ga_detect_rate"],
                "qualification": "failed_empirical", "evaluation_only": True, "fit_or_SE_changed": False}), flush=True)
        after = {name: sha256(resource["path"]) for name, resource in resources.items()}
        summary["source_and_input_sha256_after"] = after
        for name, resource in resources.items():
            require(after[name] == resource["sha256"], "A source/raw input/protocol changed during postprocessing: " + resource["path"])
        summary["all_sources_and_inputs_unchanged_after_processing"] = True
        summary["status"] = "completed_experimental_threshold_only_postprocessing"
    except BaseException as error:
        summary.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        summary["postprocessing_wall_seconds"] = time.perf_counter() - started
        summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(out / "provenance.json", {**qualification, **binding, "method": "experimental_threshold_only_postprocessing",
            "status": summary["status"], "sources_and_inputs": resources, "interpretation": INTERPRETATION,
            "scientific_config_sha256": frozen["config_sha256"], "continuous_fits_refitted": False, "stderr_changed": False,
            "calibration_or_validation_raw_arrays_read": False, "command_argv": sys.argv,
            "all_sources_and_inputs_unchanged_after_processing": summary.get("all_sources_and_inputs_unchanged_after_processing", False),
            "source_and_input_sha256_after": summary.get("source_and_input_sha256_after", {}),
            "finished_utc": summary["finished_utc"]})
        write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--frozen-spec", type=Path, required=True)
    parser.add_argument("--failed-candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--experimental-profile", type=Path, help="Defaults to the evaluation tree's failed experimental profile if present")
    parser.add_argument("--preparation-record", type=Path, help="Defaults to the evaluation tree's explicit post-failure preparation record")
    args = parser.parse_args()
    apply_thresholds(args.input, args.frozen_spec, args.failed_candidate, args.out, repo=args.repo,
                     experimental_profile=args.experimental_profile, preparation_record=args.preparation_record)


if __name__ == "__main__":
    main()
