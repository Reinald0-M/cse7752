#!/usr/bin/env python3
"""Apply a published Phase 2 threshold map without changing any continuous fit.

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
PUBLICATION_CONSTANTS = {"_EMPIRICAL_CONFIG_SHA256", "_FROZEN_SPEC_SHA256"}
MODEL_FIELDS = {"solver_core": ("core_sha256", "src/poisson_decomp_phase2_core.py"),
                "response_extension": ("forward_sha256", "src/forward_model_phase2.py"),
                "forward_model": ("base_forward_sha256", "src/forward_model.py")}
INTERPRETATION = {
    "method": "Threshold-only postprocessing of a completed frozen Phase 2 continuous fit; no refit and no changed standard errors.",
    "real_presence": "Provisional. Clean-simulation empirical frequencies do not establish real-data truth or false-positive control.",
    "confidence": "An empirical_clean_null_only profile is not a validated confidence certificate.",
    "Ga": "Ga checks an internal standard only; it does not validate all components or concentrations.",
    "coefficient_unit": "Retained-window net counts, not ppm; no concentration guarantee.",
    "publication_proof": "The publisher's hashed two-literal AST proof links old/new entry sources; physical core/response/dictionary/configuration hashes must independently match.",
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


def _entry_literals(source):
    """Inspect publication constants only; never import or execute the model."""
    tree = ast.parse(source)
    values = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in PUBLICATION_CONSTANTS):
            name = node.targets[0].id
            require(name not in values and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str), "Invalid publication constant assignment")
            values[name] = node.value.value
            node.value = ast.Constant(value="PUBLICATION_VALUE")
    require(set(values) == PUBLICATION_CONSTANTS, "Missing publication hash bindings")
    normalised = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
    return values, normalised


def validate_profile(profile):
    require(profile.get("status") == "empirical_clean_null_only", "Profile is not published empirical_clean_null_only")
    require(profile.get("is_validated_confidence_certificate") is False
            and profile.get("confidence95_passed") is False, "Profile must retain its actual non-confidence scope")
    require(profile.get("empirical_target_passed") is True
            and profile.get("validation_criterion") == "empirical"
            and profile.get("validation_status") == "empirical_clean_null_only", "Profile empirical criterion did not pass")
    require(profile.get("thresholds_changed_at_publication") is False, "Publication changed the frozen thresholds")
    elements, thresholds = profile["elements"], profile["thresholds"]
    require(len(set(elements)) == len(elements) and set(elements) == set(thresholds), "Profile element/threshold map is incomplete")
    values = np.array([thresholds[name] for name in elements], float)
    require(np.isfinite(values).all() and np.all(values >= 0), "Profile thresholds must be finite and nonnegative")
    require(set(profile["validation"]["per_element"]) == set(elements)
            and all(row.get("empirical_passed") is True for row in profile["validation"]["per_element"].values()),
            "Profile lacks passed empirical summaries for every calibrated element")
    require(all(profile["validation"].get(field) is True for field in
                ("source_unchanged", "dictionary_unchanged", "all_scores_finite", "all_fit_values_valid")),
            "Profile validation did not preserve valid fit values/source/dictionary")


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
    require(pipeline == summary["scientific_config"] == profile["pipeline_config"], "Real/profile scientific configuration differs")
    require(_json_hash(pipeline) == summary["scientific_config_sha256"] == profile["config_sha256"], "Scientific configuration fingerprint differs")
    # Check the frozen current defaults statically, without a model import or JIT.
    assignment = next((node for node in ast.parse(core_path.read_text()).body
                       if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DEFAULT_CONFIG" for t in node.targets)), None)
    require(assignment is not None and isinstance(assignment.value, ast.Dict), "Cannot inspect current core DEFAULT_CONFIG")
    nodes = {ast.literal_eval(key): value for key, value in zip(assignment.value.keys, assignment.value.values)}
    current = {key: ast.literal_eval(nodes[key]) for key in pipeline}
    require(current == pipeline, "Current core scientific defaults differ from published/calibrated science")


def _publication_checks(repo, profile_path, publication_path, summary, profile):
    publication = json.loads(publication_path.read_text())
    require(publication.get("status") == "published_empirical_only_profile", "No completed profile-publication proof")
    require(publication.get("physical_model_unchanged") is True and publication.get("thresholds_changed") is False,
            "Publication did not preserve the physical model/frozen thresholds")
    entry_path = repo / "src/poisson_decomp.py"
    profile_hash, entry_hash = sha256(profile_path), sha256(entry_path)
    require(profile_hash == publication["profile_sha256"], "Published profile hash mismatch")
    require(entry_hash == publication["entry_after_sha256"], "Current entry differs from the published source")
    require(summary["sources"]["solver"]["sha256"] == publication["entry_before_sha256"]
            == profile["entry_sha256_at_calibration"], "Real fit did not use the same prepublication entry")
    require(publication["source_snapshot_before"]["entry_sha256"] == publication["entry_before_sha256"]
            and publication["source_snapshot_after"]["entry_sha256"] == entry_hash,
            "Publication entry snapshots are inconsistent")
    literals, normalised = _entry_literals(entry_path.read_text())
    require(literals["_EMPIRICAL_CONFIG_SHA256"] == profile_hash
            and literals["_FROZEN_SPEC_SHA256"] == profile["frozen_spec_sha256"], "Current entry publication constants do not bind this profile")
    proof = publication["entry_literal_AST_proof"]
    require(proof.get("status") == "only_two_publication_literals_changed"
            and proof.get("all_other_entry_logic_unchanged") is True
            and proof["normalised_AST_sha256"] == normalised, "Entry publication AST proof is inconsistent")
    require(set(proof["changed_constants"]) == PUBLICATION_CONSTANTS, "Unexpected publication constants changed")
    for name, expected in literals.items():
        require(proof["changed_constants"][name]["after"] == expected, "Publication-literal proof value mismatch")
    resources = {"profile": _resource(profile_path), "publication_record": _resource(publication_path),
                 "current_entry": _resource(entry_path)}
    physical = {}
    for source_name, (field, relative) in MODEL_FIELDS.items():
        path = repo / relative
        current_hash = sha256(path)
        require(current_hash == profile[field] == summary["sources"][source_name]["sha256"], "Changed physical component: " + source_name)
        for stage in ("source_snapshot_before", "source_snapshot_after"):
            require(publication[stage][field] == current_hash, "Publication source snapshot differs: " + field)
        resources[source_name] = _resource(path)
        physical[field] = current_hash
    physical_hash = _json_hash(physical)
    require(physical_hash == profile["physical_model_sha256"]
            == publication["physical_model_before_sha256"] == publication["physical_model_after_sha256"], "Physical-model digest differs")
    protocol_files = {"frozen_spec": ("frozen_thresholds_unvalidated.json", "frozen_spec_sha256"),
                      "validation_record": ("empirical_clean_null_only_candidate.json", "validation_record_sha256"),
                      "validation_start": ("validation_start_spec.json", "validation_start_spec_sha256")}
    for name, (filename, field) in protocol_files.items():
        path = publication_path.parent / filename
        require(sha256(path) == profile[field] == publication[field], "Protocol proof digest mismatch: " + name)
        resources[name] = _resource(path)
    frozen = json.loads(Path(resources["frozen_spec"]["path"]).read_text())
    candidate = json.loads(Path(resources["validation_record"]["path"]).read_text())
    require(frozen["status"] == "frozen_unvalidated" and frozen["validation_scores_or_truth_read"] is False,
            "Calibration-only freeze stage is not preserved")
    require(candidate["status"] == "empirical_clean_null_only" and candidate["validation_scores_or_truth_read"] is True,
            "Final empirical validation stage is not complete")
    require(profile["thresholds"] == frozen["thresholds"] == candidate["thresholds"], "Thresholds changed after calibration freeze")
    for field in ("config_sha256", "dictionary_sha256", "core_sha256", "forward_sha256", "base_forward_sha256"):
        require(profile[field] == frozen[field] == candidate[field], "Protocol scientific binding differs: " + field)
    return publication, resources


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
        fig.text(.01, .012, "Threshold-only postprocessing; cached means/SE unchanged. Real detections provisional; no ppm guarantee.", fontsize=8)
        fig.tight_layout(rect=(0, .04, 1, 1))
        fig.savefig(directory / f"row_{index:04d}.png", dpi=150)
        plt.close(fig)


def rethreshold(input_path, profile_path, out, *, repo=ROOT, publication_record=None):
    repo, profile_path, out = Path(repo).resolve(), Path(profile_path).resolve(), Path(out).resolve()
    root = _cache_root(input_path)
    require(not out.exists() and not out.is_relative_to(root), "Output must be new and outside the source cache")
    profile = json.loads(profile_path.read_text())
    validate_profile(profile)
    publication_record = (Path(publication_record).resolve() if publication_record else
                          repo / "outputs/rebuild_phase2_calibration_01/results/profile_publication.json")
    old_summary = json.loads((root / "summary.json").read_text())
    require(old_summary.get("status") == "completed", "Input real run is incomplete or already postprocessed")
    config = json.loads((root / "configuration_effective.json").read_text())
    require(_json_hash(config) == old_summary["config_effective_sha256"], "Input effective configuration checksum differs")
    require(config.get("detection_threshold") is not None and config.get("calibration_path") is None,
            "Expected the original explicitly thresholded, uncalibrated real cache")
    _check_science(old_summary, config, profile, repo / "src/poisson_decomp_phase2_core.py")
    publication, resources = _publication_checks(repo, profile_path, publication_record, old_summary, profile)
    old_repo = Path(old_summary["sources"]["solver"]["path"]).parents[1]
    dictionary = repo / Path(old_summary["sources"]["dictionary"]["path"]).relative_to(old_repo)
    require(sha256(dictionary) == old_summary["sources"]["dictionary"]["sha256"] == profile["dictionary_sha256"], "Dictionary bytes differ")
    resources.update(dictionary=_resource(dictionary), input_summary=_resource(root / "summary.json"),
                     input_configuration=_resource(root / "configuration_effective.json"),
                     input_requested_configuration=_resource(root / "configuration_input.json"),
                     application_tool=_resource(__file__))
    require(resources["input_requested_configuration"]["sha256"] == old_summary["config_input_sha256"], "Input requested configuration checksum differs")
    evaluator = repo / "tools/evaluate_real.py"
    require(sha256(evaluator) == old_summary["sources"]["evaluation_script"]["sha256"], "Real-cache recording implementation changed")
    resources["real_evaluator"] = _resource(evaluator)
    started = time.perf_counter()
    summary = {"status": "running", "method": "threshold_only_postprocessing", "started_utc": datetime.now(timezone.utc).isoformat(),
               "command_argv": sys.argv, "python": sys.version, "python_executable": sys.executable,
               "interpretation": INTERPRETATION, "continuous_fits_refitted": False, "stderr_changed": False,
               "calibration_or_validation_raw_arrays_read": False, "input_cache": str(root), "sources_and_inputs": resources,
               "profile_status": profile["status"], "confidence95_passed": False,
               "is_validated_confidence_certificate": False, "scientific_config_sha256": profile["config_sha256"],
               "published_hash_proof_reference": resources["publication_record"], "datasets": {}}
    out.mkdir(parents=True, exist_ok=False)
    snapshots = out / "protocol_snapshots"
    snapshots.mkdir()
    for name in ("profile", "publication_record", "frozen_spec", "validation_record", "validation_start"):
        shutil.copyfile(resources[name]["path"], snapshots / (name + ".json"))
    shutil.copyfile(root / "summary.json", out / "continuous_fit_summary.json")
    shutil.copyfile(root / "configuration_effective.json", out / "continuous_fit_configuration.json")
    shutil.copyfile(root / "configuration_input.json", out / "continuous_fit_requested_configuration.json")
    write_json(out / "thresholding_configuration.json", {"profile_sha256": resources["profile"]["sha256"],
        "thresholds": profile["thresholds"], "comparison": "unchanged_raw_z > element_threshold",
        "scientific_config_sha256": profile["config_sha256"], "continuous_fit_config_effective_sha256": old_summary["config_effective_sha256"],
        "continuous_fits_refitted": False, "stderr_changed": False})
    write_json(out / "summary.json", summary)
    try:
        for filename, n, plot in DATASETS:
            directory = root / Path(filename).stem
            names = ["fit_arrays.npz", "input_snapshot.npz", "nuisance.json", "rows.json", "metadata.json", "solver_metadata.json"]
            cache_resources = {name: _resource(directory / name) for name in names}
            for name, record in cache_resources.items():
                resources[Path(filename).stem + "/" + name] = record
            require(cache_resources["fit_arrays.npz"]["sha256"] == old_summary["datasets"][filename]["fit_arrays_sha256"], "Cached fit-array checksum differs")
            metadata = json.loads((directory / "metadata.json").read_text())
            require(metadata["n"] == n and metadata["scientific_config_sha256"] == profile["config_sha256"], "Dataset cohort/config binding differs")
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
            vector = threshold_vector(profile, elements)
            corrected = threshold_arrays(arrays, vector)
            with np.load(directory / "input_snapshot.npz", allow_pickle=False) as original:
                for name in ("observed", "energy_keV"):
                    require(array_identity(arrays[name]) == array_identity(original[name]), "Input snapshot differs: " + name)
            rows, nuisance = json.loads((directory / "rows.json").read_text()), json.loads((directory / "nuisance.json").read_text())
            require(len(rows) == len(nuisance) == n, "Incomplete row/nuisance metadata")
            selected = _representative_rows(rows) if plot else []
            require(not plot or len(selected) == 3, "NIST cache does not have three distinct sample IDs")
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
            for name, renamed in [("fit_arrays.npz", "fit_arrays_uncalibrated.npz"),
                                  ("metadata.json", "metadata_uncalibrated.json"),
                                  ("solver_metadata.json", "solver_metadata_uncalibrated.json")]:
                shutil.copyfile(directory / name, destination / renamed)
            grid_hash = hashlib.sha256(np.asarray(arrays["energy_keV"], dtype="<f8").tobytes()).hexdigest()
            require(grid_hash == metadata["energy_sha256"], "Cached real energy hash differs")
            present = corrected["present"]
            revised = {**metadata, "method": "threshold_only_postprocessing", "continuous_fits_refitted": False,
                       "stderr_changed": False, "continuous_arrays_unchanged": invariants,
                       "nuisance_bytes_unchanged": True, "raw_z_recomputes_exactly": True,
                       "median_n_detected_per_spectrum": float(np.median(present.sum(axis=1))),
                       "Ga_detect_rate": float(present[:, elements.index("Ga")].mean()) if "Ga" in elements else 0.,
                       "presence_status": "provisional_real_data_detection", "interpretation": INTERPRETATION,
                       "solver_calibration_status": "empirical_clean_null_only", "confidence95_passed": False,
                       "is_validated_confidence_certificate": False, "calibration_grid_matches": grid_hash == profile["grid_sha256"],
                       "profile_sha256": resources["profile"]["sha256"], "published_hash_proof_reference": resources["publication_record"],
                       "cache_resources": cache_resources, "plot_rows": selected,
                       "runtime_scope": "fit_wall_seconds is the original cached continuous fit; threshold postprocessing performs no fit",
                       "fit_arrays_sha256": sha256(destination / "fit_arrays.npz")}
            write_json(destination / "metadata.json", revised)
            write_json(destination / "solver_metadata.json", {"method": "threshold_only_postprocessing",
                "continuous_fits_refitted": False, "stderr_changed": False, "profile_sha256": resources["profile"]["sha256"],
                "profile_status": profile["status"], "calibration_grid_matches": revised["calibration_grid_matches"],
                "mean_fit_source_metadata": "solver_metadata_uncalibrated.json", "interpretation": INTERPRETATION})
            if plot:
                _plots(arrays, rows, selected, destination / "plots", Path(filename).stem)
            summary["datasets"][filename] = revised
            write_json(out / "summary.json", summary)
            print(json.dumps({"dataset": filename, "n": n, "median_D_per_dof": revised["median_deviance_per_dof"],
                              "median_n_detected": revised["median_n_detected_per_spectrum"], "Ga_detect_rate": revised["Ga_detect_rate"],
                              "calibration_grid_matches": revised["calibration_grid_matches"], "fit_or_SE_changed": False,
                              "presence": "provisional"}), flush=True)
        for resource in resources.values():
            require(sha256(resource["path"]) == resource["sha256"], "A source/raw input/profile changed during postprocessing: " + resource["path"])
        summary["status"] = "completed_threshold_only_postprocessing"
    except BaseException as error:
        summary.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        summary["postprocessing_wall_seconds"] = time.perf_counter() - started
        summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(out / "provenance.json", {"method": "threshold_only_postprocessing", "status": summary["status"],
            "sources_and_inputs": resources, "profile_sha256": resources["profile"]["sha256"],
            "published_hash_proof_reference": resources["publication_record"],
            "scientific_config_sha256": profile["config_sha256"], "continuous_fits_refitted": False,
            "stderr_changed": False, "calibration_or_validation_raw_arrays_read": False,
            "command_argv": sys.argv, "finished_utc": summary["finished_utc"]})
        write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--publication-record", type=Path,
                        help="Defaults to outputs/rebuild_phase2_calibration_01/results/profile_publication.json")
    args = parser.parse_args()
    rethreshold(args.input, args.profile, args.out, repo=args.repo, publication_record=args.publication_record)


if __name__ == "__main__":
    main()
