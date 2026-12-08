#!/usr/bin/env python3
"""Apply frozen guarded thresholds to REAL fit caches with explicit qualification.

This is postprocessing, not a new spectral fit.  Only frozen specification and
certificate metadata are read; no calibration/validation score or truth arrays
are accessed. Mean fits, coefficients, deviance, dof and nuisance stay unchanged.
The default requires a validated confidence certificate. An explicit empirical-
only option can retain a failed confidence candidate without relabelling it.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FROZEN_SHA256 = "914c7a30078d0a0558f56bd70ffacd8d4629adf8cf1605a1d71b6aa49799efda"
DATASETS = (("nist-1640a-restr.csv", 9, True),
            ("nist-1643f-restr.csv", 9, True),
            ("train_raw.csv", 138, False))
RULE_ID = "regular_fisher_poisson_count_floor_v1"
SOURCE_KEYS = ("continuous_fit_source_sha256", "solver_sha256",
               "continuous_fit_forward_sha256", "forward_sha256")
PROOF_KEYS = SOURCE_KEYS + ("status", "normalised_continuous_ast_sha256",
                           "single_guard_assignment", "continuous_fit_ast_unchanged",
                           "forward_bytes_unchanged")
UNCHANGED_ARRAYS = ("observed", "energy_keV", "fitted", "coef", "deviance", "dof", "elements")
CAVEAT = {
    "presence_status": "provisional_real_data_detection",
    "complete_real_composition_known": False,
    "Ga_interpretation": "Ga checks the internal standard only; it does not validate all components or concentration.",
    "calibration_scope": "Certificate validation applies to its declared clean simulation distribution only, not real-data truth or real-data false-positive control.",
    "method": "Cached continuous fits with detection-only standard-error guard and frozen certificate thresholds; no new full spectral fit.",
    "guard_caveat": "Regular Fisher information safeguard, not a sampling-variance or coverage theorem for biased, boundary or support-selected estimates.",
    "plot_selection": "First row for each distinct sample, in original input order, at most three per NIST file; never selected by residual size.",
}


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_identity(array):
    array = np.asarray(array)
    return {"dtype": array.dtype.str, "shape": list(array.shape),
            "bytes_sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest()}


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _require_equal(actual, expected, description):
    if actual != expected:
        raise ValueError(f"Binding mismatch: {description}")


def _first_sample_rows(rows, limit=3):
    selected, seen = [], set()
    for index, row in enumerate(rows):
        sample = row.get("sample", row.get("sample_id"))
        if sample is None or isinstance(sample, (dict, list)):
            raise ValueError("NIST plotting requires scalar sample identifiers on every row")
        if sample not in seen:
            selected.append(index)
            seen.add(sample)
            if len(selected) == limit:
                break
    return selected


def _certificate_qualification(certificate, frozen, allow_empirical_only=False):
    """Inspect certificate summaries only, never validation score/truth resources."""
    rows = certificate.get("validation", {}).get("per_element", {})
    if set(rows) != set(frozen["elements"]) or not rows:
        raise ValueError("Certificate does not cover every frozen element")
    status = certificate.get("status")
    if status == "validated_clean_null":
        if not all(row.get("passed") is True for row in rows.values()):
            raise ValueError("Certificate does not declare passed validation for every frozen element")
        return {"mode": "validated_clean_null", "empirical_only": False,
                "certificate_status": status, "confidence95_passed": True,
                "is_validated_confidence_certificate": True,
                "empirical_per_element_requirement_passed": True,
                "confidence_level": frozen["confidence"], "installed_as_default": False}
    if status != "failed_candidate" or not allow_empirical_only:
        raise ValueError("A validated_clean_null certificate is required; failed_candidate needs explicit --allow-empirical-only")
    if any(row.get("passed") is not True and row.get("passed") is not False for row in rows.values()):
        raise ValueError("Failed candidate has incomplete confidence pass/fail summaries")
    if all(row["passed"] for row in rows.values()):
        raise ValueError("Failed-candidate status contradicts its confidence summaries")
    target = float(frozen["target_fpr"])
    rates, uppers = [], []
    for name, row in rows.items():
        n, fp = row.get("n_absent_validation"), row.get("FP_validation")
        if type(n) is not int or type(fp) is not int or n <= 0 or not 0 <= fp <= n:
            raise ValueError(f"Invalid empirical validation counts for {name}")
        empirical = float(row.get("empirical_FPR_validation", np.nan))
        if not np.isfinite(empirical) or not np.isclose(empirical, fp / n, rtol=1e-12, atol=1e-15):
            raise ValueError(f"Empirical FPR does not match certificate counts for {name}")
        if empirical > target:
            raise ValueError(f"Empirical-only requirement fails for {name}: {empirical} > {target}")
        upper = float(row.get("one_sided_CP_upper", np.nan))
        if not np.isfinite(upper) or not 0 <= upper <= 1:
            raise ValueError(f"Incomplete confidence-bound summary for {name}")
        rates.append(empirical)
        uppers.append(upper)
    return {"mode": "empirical_only_not_validated_confidence_certificate", "empirical_only": True,
            "certificate_status": "failed_candidate", "confidence95_passed": False,
            "is_validated_confidence_certificate": False,
            "empirical_per_element_requirement_passed": True,
            "empirical_target_fpr": target, "max_empirical_FPR_validation": max(rates),
            "max_one_sided_CP_upper_validation": max(uppers), "confidence_level": frozen["confidence"],
            "installed_as_default": False,
            "interpretation": "The originally frozen thresholds meet the empirical per-element FPR criterion only. The extra confidence-bound criterion failed; failed_candidate is retained and this is not a validated confidence certificate."}


def _load_protocol(frozen_path, proof_path, certificate_path, target_repo, expected_frozen_sha,
                   allow_empirical_only=False):
    frozen_hash = _sha(frozen_path)
    declared_hash = (frozen_path.parent / "frozen_spec.sha256").read_text().strip()
    _require_equal(frozen_hash, declared_hash, "frozen specification digest file")
    _require_equal(frozen_hash, expected_frozen_sha, "explicit expected frozen specification")
    frozen = json.loads(frozen_path.read_text())
    certificate = json.loads(certificate_path.read_text())
    supplied_proof = json.loads(proof_path.read_text())
    if frozen.get("status") != "frozen_unvalidated" or frozen.get("uncertainty_rule_id") != RULE_ID:
        raise ValueError("Unsupported frozen guard specification")
    _require_equal(certificate.get("frozen_spec_sha256"), frozen_hash, "certificate frozen-spec digest")
    validation = certificate.get("validation", {})
    if validation.get("source_unchanged") is not True or validation.get("cached_resources_unchanged") is not True:
        raise ValueError("Certificate does not report unchanged validation source/resources")
    qualification = _certificate_qualification(certificate, frozen, allow_empirical_only)
    for key in SOURCE_KEYS + ("uncertainty_rule_id", "uncertainty_rule", "config_sha256",
                              "dictionary_sha256", "grid_sha256", "elements", "thresholds",
                              "score_floor", "safety_factor", "target_fpr", "confidence",
                              "rescore_tool_sha256"):
        _require_equal(certificate.get(key), frozen.get(key), "certificate/frozen " + key)
    if supplied_proof.get("status") != "verified_detection_only_equivalence":
        raise ValueError("A verified detection-only equivalence proof is required")
    for key in PROOF_KEYS:
        _require_equal(supplied_proof.get(key), frozen["equivalence_proof"].get(key), "frozen/provided proof " + key)
        _require_equal(certificate["equivalence_proof"].get(key), supplied_proof.get(key), "certificate/provided proof " + key)
    tool_path = Path(__file__).with_name("rescore_poisson_uncertainty.py")
    _require_equal(_sha(tool_path), frozen["rescore_tool_sha256"], "frozen AST-proof/rescoring tool")
    snapshots = frozen_path.parent / "source_snapshots"
    sources = {
        "continuous_solver": (snapshots / "continuous_fit_solver.py", frozen["continuous_fit_source_sha256"]),
        "continuous_forward": (snapshots / "continuous_fit_forward.py", frozen["continuous_fit_forward_sha256"]),
        "guarded_solver_snapshot": (snapshots / "guarded_solver.py", frozen["solver_sha256"]),
        "guarded_forward_snapshot": (snapshots / "guarded_forward.py", frozen["forward_sha256"]),
        "target_solver": (target_repo / "src/poisson_decomp.py", frozen["solver_sha256"]),
        "target_forward": (target_repo / "src/forward_model.py", frozen["forward_sha256"]),
    }
    for name, (path, expected) in sources.items():
        _require_equal(_sha(path), expected, name)
    tool = _module(tool_path, "_real_cache_frozen_equivalence_tool")
    target = tool._module(sources["target_solver"][0], "_real_cache_guard_target")
    return frozen, certificate, supplied_proof, tool, target, sources, qualification


def _real_cache_root(path):
    path = Path(path).resolve()
    if (path / "summary.json").is_file():
        return path
    if (path / "results/summary.json").is_file():
        return path / "results"
    raise ValueError("Supply an evaluate_real result root or its enclosing run root")


def _load_real_cache(root, frozen):
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "completed":
        raise ValueError("Real cache must be a complete evaluate_real run")
    expected_sources = {"solver": frozen["continuous_fit_source_sha256"],
                        "forward_model": frozen["continuous_fit_forward_sha256"],
                        "dictionary": frozen["dictionary_sha256"]}
    for name, expected in expected_sources.items():
        _require_equal(summary.get("sources", {}).get(name, {}).get("sha256"), expected, "old real-cache " + name)
    _require_equal(summary.get("scientific_config_sha256"), frozen["continuous_fit_config_sha256"], "old real-cache fit configuration")
    config_path = root / "configuration_effective.json"
    config = json.loads(config_path.read_text())
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    _require_equal(hashlib.sha256(canonical).hexdigest(), summary["config_effective_sha256"], "old effective configuration bytes")
    records = []
    for filename, expected_n, plot_nist in DATASETS:
        directory = root / Path(filename).stem
        required = ["fit_arrays.npz", "input_snapshot.npz", "nuisance.json", "rows.json", "metadata.json", "solver_metadata.json"]
        resources = {name: {"path": str(directory / name), "sha256": _sha(directory / name)} for name in required}
        _require_equal(resources["fit_arrays.npz"]["sha256"], summary["datasets"][filename]["fit_arrays_sha256"], "old fit-array recorded checksum")
        metadata = json.loads((directory / "metadata.json").read_text())
        _require_equal(metadata["scientific_config_sha256"], frozen["continuous_fit_config_sha256"], "dataset fit configuration")
        _require_equal(metadata["config_effective_sha256"], summary["config_effective_sha256"], "dataset effective configuration")
        for name, expected in expected_sources.items():
            _require_equal(metadata["sources"][name]["sha256"], expected, "dataset source " + name)
        with np.load(directory / "fit_arrays.npz", allow_pickle=False) as stored:
            arrays = {name: np.array(stored[name], copy=True) for name in stored.files}
        missing = set(UNCHANGED_ARRAYS + ("stderr", "raw_z", "present")) - set(arrays)
        if missing:
            raise ValueError(f"Incomplete real fit cache: {sorted(missing)}")
        coef, se = arrays["coef"], arrays["stderr"]
        elements = arrays["elements"].astype(str).tolist()
        if len(set(elements)) != len(elements) or any(name not in frozen["thresholds"] for name in elements):
            raise ValueError("Real element labels are not a unique subset of the frozen certificate")
        if coef.shape != (expected_n, len(elements)) or se.shape != coef.shape:
            raise ValueError("Real coefficient/SE shape or complete cohort size differs")
        if arrays["deviance"].shape != (expected_n,) or arrays["dof"].shape != (expected_n,) or np.any(arrays["dof"] <= 0):
            raise ValueError("Invalid cached real deviance/dof")
        if not np.isfinite(arrays["deviance"]).all() or not np.isfinite(arrays["dof"]).all():
            raise ValueError("Nonfinite cached real deviance/dof")
        if arrays["present"].shape != coef.shape or arrays["raw_z"].shape != coef.shape:
            raise ValueError("Invalid cached detection-array shapes")
        if arrays["observed"].shape != arrays["fitted"].shape or arrays["observed"].shape[0] != expected_n:
            raise ValueError("Observed/fitted arrays do not match the full cohort")
        if arrays["energy_keV"].shape != (arrays["observed"].shape[1],):
            raise ValueError("Invalid cached energy grid")
        energy_sha = hashlib.sha256(np.asarray(arrays["energy_keV"], dtype="<f8").tobytes()).hexdigest()
        _require_equal(energy_sha, metadata["energy_sha256"], "real-cache energy grid")
        with np.load(directory / "input_snapshot.npz", allow_pickle=False) as original:
            for name in ("observed", "energy_keV"):
                _require_equal(_array_identity(arrays[name]), _array_identity(original[name]), "input snapshot " + name)
        nuisance = json.loads((directory / "nuisance.json").read_text())
        rows = json.loads((directory / "rows.json").read_text())
        if not isinstance(nuisance, list) or len(nuisance) != expected_n or len(rows) != expected_n:
            raise ValueError("Incomplete per-spectrum nuisance/sample metadata")
        fallback = np.maximum(1., np.asarray(arrays["deviance"], float) / arrays["dof"])
        phi = np.array([row.get("phi", fallback[index]) for index, row in enumerate(nuisance)], float)
        if not np.isfinite(phi).all() or np.any(phi < 1):
            raise ValueError("Cached real phi must be finite and at least one")
        records.append({"filename": filename, "directory": directory, "arrays": arrays,
                        "elements": elements, "phi": phi, "rows": rows, "nuisance": nuisance,
                        "old_metadata": metadata, "resources": resources,
                        "plot_rows": _first_sample_rows(rows) if plot_nist else [],
                        "calibration_grid_matches": energy_sha == frozen["grid_sha256"],
                        "phi_vs_deviance_max_abs_difference": float(np.max(np.abs(phi - fallback)))})
    return summary, config, records


def _apply_guard(target, tool, arrays, phi, thresholds):
    untouched = {name: _array_identity(array) for name, array in arrays.items()}
    reserved = {"old_stderr", "old_raw_z", "old_present", "phi", "thresholds"}
    if reserved & set(arrays):
        raise ValueError("Cache already contains guard-application audit fields; use the original continuous-fit cache")
    coef = np.asarray(arrays["coef"], float)
    old_se = np.asarray(arrays["stderr"], float)
    stderr = target.poisson_stderr_floor(coef, old_se, phi)
    expected, score = tool._correct(coef, old_se, phi)
    np.testing.assert_array_equal(stderr, expected)
    np.testing.assert_array_equal(tool._scores(coef, stderr), score)
    if not np.isfinite(score).all():
        raise ValueError("Guarded real scores are nonfinite")
    for name, identity in untouched.items():
        _require_equal(_array_identity(arrays[name]), identity, "guard mutated cached " + name)
    result = dict(arrays)
    result.update(old_stderr=arrays["stderr"], old_raw_z=arrays["raw_z"], old_present=arrays["present"],
                  stderr=stderr, raw_z=score, present=score > thresholds[None, :],
                  phi=phi, thresholds=thresholds)
    for name in UNCHANGED_ARRAYS:
        _require_equal(_array_identity(result[name]), untouched[name], "changed continuous result " + name)
    return result


def _plot_selected(record, directory, empirical_only=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arrays = record["arrays"]
    energy, observed, fitted = arrays["energy_keV"], arrays["observed"], arrays["fitted"]
    residual = arrays.get("signed_deviance_residual")
    if residual is None:
        safe = np.maximum(fitted, 1e-12)
        terms = safe - observed
        positive = observed > 0
        terms[positive] += observed[positive] * (np.log(observed[positive]) - np.log(safe[positive]))
        residual = np.sign(observed - fitted) * np.sqrt(2 * np.maximum(terms, 0))
    directory.mkdir(exist_ok=False)
    for index in record["plot_rows"]:
        sample = record["rows"][index].get("sample", record["rows"][index].get("sample_id"))
        reduced = arrays["deviance"][index] / arrays["dof"][index]
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
        axes[0].plot(energy, observed[index], color="black", lw=.8, label="Observed raw counts")
        axes[0].plot(energy, fitted[index], color="#b5743d", lw=.9, label="Cached fitted mean (unchanged)")
        axes[0].set_ylabel("Counts per channel")
        axes[0].set_title(f"{Path(record['filename']).stem} | row {index} | sample {sample} | D/dof={reduced:.3f}")
        axes[0].legend(fontsize=8)
        axes[1].plot(energy, residual[index], color="#234b68", lw=.8)
        axes[1].axhline(0, color="0.5", lw=.6)
        axes[1].set(xlabel="Energy (keV)", ylabel="Signed deviance\nresidual")
        for ax in axes:
            ax.grid(alpha=.15)
        footer = ("Cached mean fit; uncertainty/detection postprocessing only. Composition unknown; real detections provisional.")
        if empirical_only:
            footer = "Empirical-only frozen thresholds; CP95 criterion failed. Cached mean fit; real detections provisional."
        fig.text(.01, .012, footer, fontsize=8)
        fig.tight_layout(rect=(0, .04, 1, 1))
        fig.savefig(directory / f"row_{index:04d}.png", dpi=150)
        plt.close(fig)


def apply(input_path, target_repo, certificate_path, frozen_path, proof_path, out,
          expected_frozen_sha=EXPECTED_FROZEN_SHA256, *, allow_empirical_only=False):
    input_root = _real_cache_root(input_path)
    target_repo = Path(target_repo).resolve()
    certificate_path, frozen_path, proof_path = map(lambda p: Path(p).resolve(),
                                                    (certificate_path, frozen_path, proof_path))
    out = Path(out).resolve()
    if out.exists() or out.is_relative_to(input_root):
        raise FileExistsError("Output must be a new directory outside the original real-cache tree")
    frozen, certificate, supplied_proof, tool, target, sources, qualification = _load_protocol(
        frozen_path, proof_path, certificate_path, target_repo, expected_frozen_sha, allow_empirical_only)
    if qualification["empirical_only"] and not any("empirical_only" in part for part in out.parts):
        raise ValueError("Empirical-only application requires --out path to explicitly contain empirical_only")
    interpretation = dict(CAVEAT)
    if qualification["empirical_only"]:
        interpretation["calibration_scope"] = "Empirical per-element FPR criterion met on the declared clean simulations only; the extra CP95 criterion failed. This remains failed_candidate, not a validated confidence certificate, and gives no real-data FPR guarantee."
    old_summary, old_config, records = _load_real_cache(input_root, frozen)
    old_repo = Path(old_summary["sources"]["solver"]["path"]).parents[1]
    old_dictionary = Path(old_summary["sources"]["dictionary"]["path"])
    try:
        dictionary = target_repo / old_dictionary.relative_to(old_repo)
    except ValueError:
        dictionary = Path(frozen["effective_config"]["dictionary_path"])
    _require_equal(_sha(dictionary), frozen["dictionary_sha256"], "target dictionary")
    effective = target._effective_config({**old_config, "dictionary_path": str(dictionary.resolve()),
                                          "calibration_path": str(certificate_path), "detection_threshold": None})
    pipeline, fingerprint = target.configuration_fingerprint(effective)
    _require_equal(fingerprint, frozen["config_sha256"], "target/cache scientific configuration")
    _require_equal(fingerprint, certificate["config_sha256"], "target/certificate scientific configuration")
    target_config_sha = hashlib.sha256(json.dumps(effective, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    resources = {"old_summary": {"path": str(input_root / "summary.json"), "sha256": _sha(input_root / "summary.json")},
                 "old_configuration": {"path": str(input_root / "configuration_effective.json"), "sha256": _sha(input_root / "configuration_effective.json")},
                 "certificate": {"path": str(certificate_path), "sha256": _sha(certificate_path)},
                 "frozen_spec": {"path": str(frozen_path), "sha256": _sha(frozen_path)},
                 "provided_equivalence_proof": {"path": str(proof_path), "sha256": _sha(proof_path)},
                 "rescore_tool": {"path": str(Path(tool.__file__).resolve()), "sha256": _sha(tool.__file__)},
                 "application_tool": {"path": str(Path(__file__).resolve()), "sha256": _sha(__file__)},
                 "dictionary": {"path": str(dictionary), "sha256": _sha(dictionary)}}
    started = time.perf_counter()
    summary = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
               "method": CAVEAT["method"], "interpretation": interpretation, "continuous_fits_refitted": False,
               "qualification": qualification, "empirical_only": qualification["empirical_only"],
               "confidence95_passed": qualification["confidence95_passed"],
               "is_validated_confidence_certificate": qualification["is_validated_confidence_certificate"],
               "calibration_or_validation_score_or_truth_arrays_read": False,
               "input_cache": str(input_root), "input_resources": resources,
               "continuous_fit_sources": {key: frozen[key] for key in SOURCE_KEYS if key.startswith("continuous_")},
               "postprocessing_target_sources": {key: frozen[key] for key in SOURCE_KEYS if not key.startswith("continuous_")},
               "dictionary_sha256": frozen["dictionary_sha256"], "scientific_config_sha256": fingerprint,
               "pipeline_config": pipeline, "postprocessing_target_config_sha256": target_config_sha,
               "certificate_status": certificate["status"], "datasets": {}}
    out.mkdir(parents=True, exist_ok=False)
    snapshots = out / "source_snapshots"
    snapshots.mkdir()
    for name, (source, _) in sources.items():
        shutil.copyfile(source, snapshots / (name + ".py"))
    certificate_snapshot_name = "failed_candidate_empirical_only.json" if qualification["empirical_only"] else "certificate.json"
    summary["certificate_snapshot"] = certificate_snapshot_name
    for source, name in [(certificate_path, certificate_snapshot_name), (frozen_path, "frozen_spec.json"),
                         (proof_path, "provided_equivalence_proof.json"),
                         (input_root / "summary.json", "continuous_fit_summary.json"),
                         (input_root / "configuration_effective.json", "continuous_fit_configuration.json")]:
        shutil.copyfile(source, out / name)
    _write(out / "configuration_effective.json", effective)
    _write(out / "summary.json", summary)
    try:
        for record in records:
            before = time.perf_counter()
            arrays = record["arrays"]
            cached_for_proof = {"coef": np.asarray(arrays["coef"], float),
                                "old_stderr": np.asarray(arrays["stderr"], float), "phi": record["phi"]}
            checked_target, proof = tool._prove_equivalence(sources["continuous_solver"][0],
                sources["continuous_forward"][0], target_repo, cached_for_proof)
            for key in PROOF_KEYS:
                _require_equal(proof.get(key), supplied_proof.get(key), "recomputed real-cache AST proof " + key)
            thresholds = np.array([certificate["thresholds"][name] for name in record["elements"]], float)
            if not np.isfinite(thresholds).all() or np.any(thresholds < 0):
                raise ValueError("Certificate real-element thresholds must be finite and nonnegative")
            corrected = _apply_guard(checked_target, tool, arrays, record["phi"], thresholds)
            directory = out / Path(record["filename"]).stem
            directory.mkdir(exist_ok=False)
            with (directory / "fit_arrays.npz").open("xb") as stream:
                np.savez_compressed(stream, **corrected)
            with np.load(directory / "fit_arrays.npz", allow_pickle=False) as saved:
                unchanged = {name: _array_identity(saved[name]) == _array_identity(arrays[name])
                             for name in UNCHANGED_ARRAYS}
            if not all(unchanged.values()):
                raise RuntimeError("A saved continuous fit array changed")
            for name in ("nuisance.json", "rows.json", "input_snapshot.npz"):
                shutil.copyfile(record["directory"] / name, directory / name)
                _require_equal(_sha(directory / name), record["resources"][name]["sha256"], "unchanged cached " + name)
            for source_name, dest_name in [("fit_arrays.npz", "original_fit_arrays.npz"),
                                           ("metadata.json", "continuous_fit_metadata.json"),
                                           ("solver_metadata.json", "continuous_fit_solver_metadata.json")]:
                shutil.copyfile(record["directory"] / source_name, directory / dest_name)
            _write(directory / "equivalence_proof.json", {**proof, "verified_real_rows": len(arrays["coef"]),
                                                         "real_elements": record["elements"], "continuous_arrays_unchanged": unchanged})
            _write(directory / "solver_metadata.json", {"implementation": "reconstructed_guard_postprocessing",
                "continuous_fits_refitted": False, "sources": summary["postprocessing_target_sources"],
                "continuous_fit_sources": summary["continuous_fit_sources"], "certificate_status": certificate["status"],
                "calibration_grid_matches": record["calibration_grid_matches"], "interpretation": interpretation,
                "qualification": qualification, "empirical_only": qualification["empirical_only"],
                "confidence95_passed": qualification["confidence95_passed"],
                "is_validated_confidence_certificate": qualification["is_validated_confidence_certificate"]})
            present = corrected["present"]
            ga_rate = float(present[:, record["elements"].index("Ga")].mean()) if "Ga" in record["elements"] else 0.
            metadata = {**record["old_metadata"], "presence_status": CAVEAT["presence_status"],
                        "solver_calibration_status": certificate["status"], "interpretation": interpretation,
                        "qualification": qualification, "empirical_only": qualification["empirical_only"],
                        "confidence95_passed": qualification["confidence95_passed"],
                        "is_validated_confidence_certificate": qualification["is_validated_confidence_certificate"],
                        "calibration_grid_matches": record["calibration_grid_matches"],
                        "median_n_detected_per_spectrum": float(np.median(present.sum(axis=1))),
                        "Ga_detect_rate": ga_rate, "plot_rows": record["plot_rows"],
                        "runtime_scope": "fit_wall_seconds belongs to the cached old continuous fit; no new decompose call",
                        "continuous_fits_refitted": False, "continuous_arrays_unchanged": unchanged,
                        "nuisance_bytes_unchanged": True, "cache_resources": record["resources"],
                        "continuous_fit_sources": summary["continuous_fit_sources"],
                        "postprocessing_target_sources": summary["postprocessing_target_sources"],
                        "config_effective_scope": "Unchanged cached continuous_fit_configuration.json; target configuration is separately hashed.",
                        "postprocessing_target_config_sha256": target_config_sha,
                        "certificate_sha256": resources["certificate"]["sha256"],
                        "frozen_spec_sha256": resources["frozen_spec"]["sha256"],
                        "phi_source": "stored nuisance.phi, otherwise max(1,deviance/dof)",
                        "phi_vs_deviance_max_abs_difference": record["phi_vs_deviance_max_abs_difference"],
                        "n_stderr_increased": int(np.count_nonzero(corrected["stderr"] > arrays["stderr"])),
                        "fit_arrays_sha256": _sha(directory / "fit_arrays.npz")}
            if record["plot_rows"]:
                _plot_selected(record, directory / "plots", qualification["empirical_only"])
            metadata["postprocessing_wall_seconds"] = time.perf_counter() - before
            _write(directory / "metadata.json", metadata)
            summary["datasets"][record["filename"]] = metadata
            _write(out / "summary.json", summary)
            print(json.dumps({"dataset": record["filename"], "n": len(arrays["coef"]),
                              "median_D_per_dof": metadata["median_deviance_per_dof"],
                              "median_n_detected": metadata["median_n_detected_per_spectrum"],
                              "Ga_detect_rate": ga_rate, "plot_rows": record["plot_rows"],
                              "continuous_fits_refitted": False, "real_presence": "provisional",
                              "empirical_only": qualification["empirical_only"],
                              "confidence95_passed": qualification["confidence95_passed"]}), flush=True)
        for resource in resources.values():
            _require_equal(_sha(resource["path"]), resource["sha256"], "application input changed during processing")
        for name, (source, expected) in sources.items():
            _require_equal(_sha(source), expected, "frozen source changed during processing " + name)
        for record in records:
            for name, entry in record["resources"].items():
                _require_equal(_sha(entry["path"]), entry["sha256"], "original real-cache resource changed " + name)
        summary["status"] = ("completed_cached_guard_empirical_only_application" if qualification["empirical_only"]
                             else "completed_cached_guard_application")
    except BaseException as error:
        summary.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        summary["postprocessing_total_wall_seconds"] = time.perf_counter() - started
        summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _write(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Old evaluate_real results root or enclosing run")
    parser.add_argument("--target-repo", type=Path, required=True)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--frozen-spec", type=Path, required=True)
    parser.add_argument("--equivalence-proof", type=Path, help="Defaults to frozen-spec sibling equivalence_proof.json")
    parser.add_argument("--expected-frozen-sha256", default=EXPECTED_FROZEN_SHA256)
    parser.add_argument("--allow-empirical-only", action="store_true",
                        help="Explicitly apply an unchanged failed_candidate only when every empirical per-element FPR meets the frozen target; never treat it as a validated confidence certificate")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    proof = args.equivalence_proof or args.frozen_spec.parent / "equivalence_proof.json"
    apply(args.input, args.target_repo, args.certificate, args.frozen_spec, proof,
          args.out, args.expected_frozen_sha256, allow_empirical_only=args.allow_empirical_only)


if __name__ == "__main__":
    main()
