"""Freeze a numerical uncertainty correction, then validate cached fits once.

Freeze mode reads calibration resources only. It does not inspect validation
scores, truth, or threshold results. Cached continuous fits are never refitted.
Validation is an explicitly separate mode requiring the already frozen spec.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
RULE_ID = "regular_fisher_poisson_count_floor_v1"
RULE = "new_stderr = maximum(old_stderr, sqrt(phi * retained_element_coef)); new_z = coef/new_stderr"
THRESHOLD_RULE = "nextafter(max(score_floor, safety_factor * maximum absent calibration new_z), +infinity)"


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write(path, value):
    Path(path).write_text(json.dumps(_clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n")


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _stage_paths(path, role):
    """Resolve only an explicitly named stage; never search sibling resources."""
    path = Path(path).resolve()
    if (path / role).is_dir():
        directory, run = path / role, path
    elif path.name == role:
        directory, run = path, path.parent
    else:
        raise ValueError(f"Supply the old run root or its explicitly named {role}/ directory")
    manifest = run / "run_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    return directory, manifest


def _load_cached(path, role, *, require_complete=False):
    directory, manifest_path = _stage_paths(path, role)
    manifest = json.loads(manifest_path.read_text())
    if require_complete and manifest.get("status") != "completed":
        raise ValueError("The old complete calibration/validation job has not finished")
    generation_path = directory / "generation.json"
    generation = json.loads(generation_path.read_text())
    declared_seed = manifest.get("seeds", {}).get(role)
    if declared_seed is None or generation.get("seed") != declared_seed:
        raise ValueError(f"{role} generation seed does not match its declared role")
    fits_path, inputs_path = directory / "fits.npz", directory / "inputs.npz"
    with np.load(fits_path, allow_pickle=False) as saved:
        elements = saved["elements"].astype(str).tolist()
        coef = np.asarray(saved["coef"], float)
        stderr = np.asarray(saved["stderr"], float)
        deviance = np.asarray(saved["deviance"], float)
        dof = np.asarray(saved["dof"], float)
    if coef.ndim != 2 or stderr.shape != coef.shape or coef.shape[1] != len(elements):
        raise ValueError("Cached coefficient/SE shapes are invalid")
    n = len(coef)
    if n != manifest.get("sample_counts", {}).get(role):
        raise ValueError(f"{role} cache is not the complete declared sample count")
    if deviance.shape != (n,) or dof.shape != (n,) or np.any(dof <= 0):
        raise ValueError("Cached deviance/dof shapes or degrees of freedom are invalid")
    if not np.isfinite(coef).all() or np.any(coef < 0) or np.isnan(stderr).any() or np.any(stderr < 0):
        raise ValueError("Invalid cached continuous coefficient or standard error")
    if not np.isfinite(deviance).all() or not np.isfinite(dof).all():
        raise ValueError("Invalid cached deviance/dof")
    with np.load(inputs_path, allow_pickle=False) as truth:
        truth_elements = truth["elements"].astype(str).tolist()
        present = np.asarray(truth["present"], bool)
        energy = np.asarray(truth["energy_keV"], float)
    if present.shape != (n, len(truth_elements)):
        raise ValueError("Cached composition shape is invalid")
    truth_index = {name: j for j, name in enumerate(truth_elements)}
    absent = np.stack([~present[:, truth_index[name]] if name in truth_index else np.ones(n, bool)
                       for name in elements], axis=1)
    nuisance_path = next((directory / name for name in ("fitted_nuisance.json", "nuisance.json")
                          if (directory / name).is_file()), None)
    nuisance = json.loads(nuisance_path.read_text()) if nuisance_path else [{} for _ in range(n)]
    if isinstance(nuisance, dict):
        nuisance = nuisance.get("nuisance")
    if not isinstance(nuisance, list) or len(nuisance) != n:
        raise ValueError("Cached per-spectrum nuisance records are incomplete")
    fallback = np.maximum(1.0, deviance/dof)
    phi = np.array([row.get("phi", fallback[i]) for i, row in enumerate(nuisance)], float)
    if not np.isfinite(phi).all() or np.any(phi < 1):
        raise ValueError("Each quasi-Poisson phi must be finite and at least one")
    inputs = {"fits": fits_path, "inputs": inputs_path, "generation": generation_path}
    if nuisance_path:
        inputs["nuisance"] = nuisance_path
    hashes = {name: {"path": str(file), "sha256": _sha(file)} for name, file in inputs.items()}
    return {"directory": directory, "manifest": manifest, "manifest_path": manifest_path,
            "elements": elements, "coef": coef, "old_stderr": stderr, "phi": phi,
            "phi_source": ["nuisance.phi" if "phi" in row else "max(1,deviance/dof)" for row in nuisance],
            "phi_vs_deviance_max_abs_difference": float(np.max(np.abs(phi-fallback))),
            "deviance": deviance, "dof": dof, "energy_keV": energy, "absent": absent,
            "nuisance_path": nuisance_path, "input_resources": hashes}


def _scores(coef, stderr):
    with np.errstate(divide="ignore", invalid="ignore"):
        result = coef/stderr
    result[(coef == 0) & ~np.isfinite(result)] = 0.0
    return result


def _correct(coef, stderr, phi):
    with np.errstate(over="raise", invalid="raise"):
        result = np.maximum(stderr, np.sqrt(phi[:, None]*coef))
    score = _scores(coef, result)
    if not np.isfinite(score).all():
        raise ValueError("The declared correction still gives nonfinite scores")
    return result, score


def _prove_equivalence(old_solver, old_forward, target_repo, cached):
    """Only a single named helper and its output-SE assignment may differ."""
    target_repo = Path(target_repo).resolve()
    new_solver, new_forward = target_repo/"src/poisson_decomp.py", target_repo/"src/forward_model.py"
    if Path(old_forward).read_bytes() != new_forward.read_bytes():
        raise ValueError("Forward model changed; cached continuous fits are not proved equivalent")
    old_tree = ast.parse(Path(old_solver).read_text())
    new_tree = ast.parse(new_solver.read_text())
    helper = [node for node in new_tree.body if isinstance(node, ast.FunctionDef)
              and node.name == "poisson_stderr_floor"]
    if len(helper) != 1:
        raise ValueError("Expected exactly one poisson_stderr_floor helper in target source")
    new_tree.body.remove(helper[0])
    matches = 0
    for function in new_tree.body:
        if not isinstance(function, ast.FunctionDef) or function.name != "_fisher":
            continue
        updated = []
        for statement in function.body:
            match = (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name) and statement.targets[0].id == "se"
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Name)
                and statement.value.func.id == "poisson_stderr_floor"
                and not statement.value.keywords
                and [ast.dump(arg, include_attributes=False) for arg in statement.value.args]
                    == [ast.dump(ast.Name(id=name, ctx=ast.Load()), include_attributes=False)
                        for name in ("coef", "se", "phi")])
            if match:
                matches += 1
            else:
                updated.append(statement)
        function.body = updated
    old_dump = ast.dump(old_tree, include_attributes=False)
    new_dump = ast.dump(new_tree, include_attributes=False)
    if matches != 1 or old_dump != new_dump:
        raise ValueError("Target source contains changes beyond the single output-SE guard")
    target = _module(new_solver, "_cse7752_uncertainty_rescore_target")
    expected, _ = _correct(cached["coef"], cached["old_stderr"], cached["phi"])
    original_coef = cached["coef"].copy()
    actual = target.poisson_stderr_floor(cached["coef"], cached["old_stderr"], cached["phi"])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(cached["coef"], original_coef)
    proof = {"status": "verified_detection_only_equivalence", "single_guard_assignment": True,
        "continuous_fit_ast_unchanged": True, "forward_bytes_unchanged": True,
        "guard_matches_declared_formula_on_all_cached_rows": True,
        "coefficient_bytes_unchanged_by_guard": True,
        "normalised_continuous_ast_sha256": hashlib.sha256(old_dump.encode()).hexdigest(),
        "continuous_fit_source_sha256": _sha(old_solver), "solver_sha256": _sha(new_solver),
        "continuous_fit_forward_sha256": _sha(old_forward), "forward_sha256": _sha(new_forward),
        "scope": "Cached continuous fitting/support decisions unchanged; only returned element SE/detection scores corrected",
        "statistical_caveat": "Regular Fisher information safeguard, not a sampling-variance or coverage theorem for biased/boundary/support-selected estimates"}
    return target, proof


def _resolved_config(target, frozen_or_manifest, config_path=None):
    config = (json.loads(Path(config_path).read_text()) if config_path
              else dict(frozen_or_manifest["effective_config"]))
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    effective = target._effective_config(config)
    pipeline, fingerprint = target.configuration_fingerprint(effective)
    if fingerprint != frozen_or_manifest["config_sha256"]:
        raise ValueError("Scientific fit configuration differs from the cached fits/frozen rule")
    if _sha(effective["dictionary_path"]) != frozen_or_manifest["dictionary_sha256"]:
        raise ValueError("Dictionary bytes differ from the cached fits")
    return effective, pipeline, fingerprint


def _save_rescore(path, cached, stderr, score, thresholds):
    np.savez_compressed(path, elements=np.asarray(cached["elements"], dtype=str), coef=cached["coef"],
        old_stderr=cached["old_stderr"], stderr=stderr, phi=cached["phi"], new_z=score,
        old_z=_scores(cached["coef"], cached["old_stderr"]), absent=cached["absent"],
        thresholds=thresholds, present_candidate=score>thresholds[None, :],
        deviance=cached["deviance"], dof=cached["dof"])


def freeze_calibration(args):
    if args.calibration_dir is None:
        raise ValueError("--freeze-cal-only requires --calibration-dir")
    if args.out.exists():
        raise FileExistsError(args.out)
    cached = _load_cached(args.calibration_dir, "calibration")
    manifest = cached["manifest"]
    old_repo = args.continuous_fit_repo.resolve()
    old_solver, old_forward = old_repo/"src/poisson_decomp.py", old_repo/"src/forward_model.py"
    if _sha(old_solver) != manifest["solver_sha256"] or _sha(old_forward) != manifest["forward_sha256"]:
        raise ValueError("Continuous-fit source bytes no longer match the old job's source hashes")
    target, proof = _prove_equivalence(old_solver, old_forward, args.target_repo, cached)
    effective, pipeline, fingerprint = _resolved_config(target, manifest, args.config)
    stderr, score = _correct(cached["coef"], cached["old_stderr"], cached["phi"])
    thresholds = np.full(len(cached["elements"]), np.nan)
    per_element = {}
    for j, name in enumerate(cached["elements"]):
        values = score[cached["absent"][:, j], j]
        if not len(values):
            raise ValueError(f"No absent calibration observations for {name}")
        maximum = float(values.max())
        thresholds[j] = np.nextafter(max(args.score_floor, args.safety_factor*maximum), np.inf)
        per_element[name] = {"n_absent_calibration": len(values), "maximum_corrected_absent_z": maximum}
    args.out.mkdir(parents=True, exist_ok=False)
    snapshots = args.out/"source_snapshots"
    snapshots.mkdir()
    for source, name in [(old_solver, "continuous_fit_solver.py"), (old_forward, "continuous_fit_forward.py"),
                         (args.target_repo/"src/poisson_decomp.py", "guarded_solver.py"),
                         (args.target_repo/"src/forward_model.py", "guarded_forward.py")]:
        shutil.copyfile(source, snapshots/name)
    artifact = args.out/"rescored_calibration.npz"
    _save_rescore(artifact, cached, stderr, score, thresholds)
    _write(args.out/"equivalence_proof.json", proof)
    spec = {"schema_version": 1, "status": "frozen_unvalidated", "frozen_at_utc": _utc(),
        "uncertainty_rule_id": RULE_ID, "uncertainty_rule": RULE,
        "uncertainty_phi_rule": "stored nuisance.phi, otherwise max(1,deviance/dof); phi must be >=1",
        "old_score_status": "numerically invalid uncertainty implementation; old scores retained for audit only",
        "continuous_fits_changed": False, "validation_scores_or_truth_read": False,
        **{key: proof[key] for key in ("continuous_fit_source_sha256", "solver_sha256",
                                      "continuous_fit_forward_sha256", "forward_sha256")},
        "effective_config": effective, "pipeline_config": pipeline, "config_sha256": fingerprint,
        "continuous_fit_config_sha256": manifest["config_sha256"],
        "dictionary_sha256": manifest["dictionary_sha256"], "grid_sha256": manifest["grid_sha256"],
        "generator_sha256": manifest.get("generator_sha256"),
        "distribution": manifest["distribution"], "seeds": manifest["seeds"],
        "sample_counts": manifest["sample_counts"], "elements": cached["elements"],
        "thresholds": dict(zip(cached["elements"], thresholds.tolist())),
        "threshold_rule": THRESHOLD_RULE, "score_floor": args.score_floor,
        "safety_factor": args.safety_factor, "target_fpr": args.target_fpr, "confidence": args.confidence,
        "per_element_calibration": per_element,
        "calibration_resources": cached["input_resources"],
        "phi_vs_deviance_max_abs_difference": cached["phi_vs_deviance_max_abs_difference"],
        "calibration_artifact": artifact.name, "calibration_artifact_sha256": _sha(artifact),
        "equivalence_proof": proof, "rescore_tool_sha256": _sha(__file__),
        "confidence_scope": "pointwise one-sided per absent element, not simultaneous",
        "guarantee_scope": "none until independent validation; no perturbed/real-data guarantee",
        "default_certificate_written": False}
    _write(args.out/"frozen_spec.json", spec)
    digest = _sha(args.out/"frozen_spec.json")
    (args.out/"frozen_spec.sha256").write_text(digest+"\n")
    print(f"Frozen corrected calibration thresholds at {spec['frozen_at_utc']}", flush=True)
    print(f"frozen_spec_sha256={digest}; threshold range={thresholds.min():.8g}..{thresholds.max():.8g}", flush=True)
    print("No validation scores or truth were read; this is not a validated certificate.", flush=True)
    return 0


def validate_cached(args):
    if args.frozen_spec is None:
        raise ValueError("--validate-cached requires --frozen-spec")
    if args.out.exists():
        raise FileExistsError(args.out)
    spec_path = args.frozen_spec.resolve()
    spec_hash = _sha(spec_path)
    declared = (spec_path.parent/"frozen_spec.sha256").read_text().strip()
    if spec_hash != declared or (args.expected_frozen_sha256 and spec_hash != args.expected_frozen_sha256):
        raise ValueError("Frozen specification hash mismatch")
    frozen = json.loads(spec_path.read_text())
    if frozen.get("status") != "frozen_unvalidated" or frozen.get("uncertainty_rule_id") != RULE_ID:
        raise ValueError("Unsupported frozen specification")
    if frozen["rescore_tool_sha256"] != _sha(__file__):
        raise ValueError("Rescoring implementation changed after threshold freeze")
    artifact = spec_path.parent/frozen["calibration_artifact"]
    if _sha(artifact) != frozen["calibration_artifact_sha256"]:
        raise ValueError("Frozen calibration data hash mismatch")
    with np.load(artifact, allow_pickle=False) as stored:
        calibration = {key: np.asarray(stored[key]) for key in
                       ("coef", "old_stderr", "phi", "new_z", "absent", "thresholds", "deviance", "dof")}
        calibration["elements"] = stored["elements"].astype(str).tolist()
    old_solver = spec_path.parent/"source_snapshots/continuous_fit_solver.py"
    old_forward = spec_path.parent/"source_snapshots/continuous_fit_forward.py"
    if (_sha(old_solver) != frozen["continuous_fit_source_sha256"]
            or _sha(old_forward) != frozen["continuous_fit_forward_sha256"]):
        raise ValueError("Frozen continuous-fit source snapshot hash mismatch")
    target, proof = _prove_equivalence(old_solver, old_forward, args.target_repo, calibration)
    if proof["solver_sha256"] != frozen["solver_sha256"] or proof["forward_sha256"] != frozen["forward_sha256"]:
        raise ValueError("Target guarded source changed after the threshold freeze")
    effective, pipeline, fingerprint = _resolved_config(target, frozen, args.config)
    args.out.mkdir(parents=True, exist_ok=False)
    _write(args.out/"validation_start_spec.json", {"started_utc": _utc(), "frozen_spec_sha256": spec_hash,
        "solver_sha256": proof["solver_sha256"], "forward_sha256": proof["forward_sha256"],
        "config_sha256": fingerprint, "equivalence_proof": proof,
        "note": "Written before opening cached validation fits or composition"})
    started = time.perf_counter()
    cached = _load_cached(args.validate_cached, "validation", require_complete=True)
    manifest = cached["manifest"]
    bindings = {"solver_sha256": frozen["continuous_fit_source_sha256"],
                "forward_sha256": frozen["continuous_fit_forward_sha256"],
                "config_sha256": frozen["continuous_fit_config_sha256"],
                "dictionary_sha256": frozen["dictionary_sha256"], "grid_sha256": frozen["grid_sha256"]}
    if any(manifest.get(key) != value for key, value in bindings.items()):
        raise ValueError("Cached validation does not belong to the frozen continuous-fit pipeline")
    if manifest.get("seeds") != frozen["seeds"] or manifest.get("sample_counts") != frozen["sample_counts"]:
        raise ValueError("Cached validation seeds/sample counts differ from the frozen protocol")
    if cached["elements"] != frozen["elements"] or calibration["elements"] != frozen["elements"]:
        raise ValueError("Element ordering differs from the frozen calibration")
    thresholds = np.array([frozen["thresholds"][name] for name in frozen["elements"]])
    np.testing.assert_array_equal(thresholds, calibration["thresholds"])
    stderr, score = _correct(cached["coef"], cached["old_stderr"], cached["phi"])
    actual = target.poisson_stderr_floor(cached["coef"], cached["old_stderr"], cached["phi"])
    np.testing.assert_array_equal(actual, stderr)
    detected = score>thresholds[None, :]
    confidence, target_fpr = frozen["confidence"], frozen["target_fpr"]
    min_absent = math.ceil(math.log1p(-confidence)/math.log1p(-target_fpr))
    per_element = {}
    for j, name in enumerate(frozen["elements"]):
        n = int(cached["absent"][:, j].sum())
        fp = int(np.count_nonzero(cached["absent"][:, j] & detected[:, j]))
        upper = None if n == 0 else (1.0 if fp == n else float(beta.ppf(confidence, fp+1, n-fp)))
        per_element[name] = {"n_absent_calibration": int(calibration["absent"][:, j].sum()),
            "n_absent_validation": n, "FP_validation": fp, "empirical_FPR_validation": fp/n if n else None,
            "one_sided_CP_upper": upper, "passed": bool(n>=min_absent and upper is not None and upper<=target_fpr)}
    unchanged = (_sha(args.target_repo/"src/poisson_decomp.py") == frozen["solver_sha256"]
                 and _sha(args.target_repo/"src/forward_model.py") == frozen["forward_sha256"])
    resources_unchanged = all(_sha(item["path"]) == item["sha256"] for item in cached["input_resources"].values())
    passed = bool(per_element and unchanged and resources_unchanged and all(row["passed"] for row in per_element.values()))
    _save_rescore(args.out/"rescored_validation.npz", cached, stderr, score, thresholds)
    if cached["nuisance_path"]:
        shutil.copyfile(cached["nuisance_path"], args.out/"cached_validation_nuisance.json")
    _write(args.out/"equivalence_proof.json", proof)
    certificate = {**frozen, "status": "validated_clean_null" if passed else "failed_candidate",
        "validated_at_utc": _utc(), "frozen_spec_sha256": spec_hash,
        "pipeline_config": pipeline, "effective_config": effective, "config_sha256": fingerprint,
        "equivalence_proof": proof, "validation_resources": cached["input_resources"],
        "validation": {"per_element": per_element, "source_unchanged": unchanged,
            "cached_resources_unchanged": resources_unchanged, "min_absent_validation_for_zero_FP": min_absent},
        "guarantee_scope": "declared clean simulation only; not perturbed or real data",
        "rescore_runtime_s": time.perf_counter()-started, "default_certificate_written": False}
    destination = args.out/("validated_clean_null_candidate.json" if passed else "failed_candidate.json")
    _write(destination, certificate)
    print(f"{certificate['status']}: {destination}", flush=True)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze-cal-only", action="store_true")
    modes.add_argument("--validate-cached", type=Path, metavar="COMPLETED_OLD_RUN_OR_VALIDATION_DIR")
    parser.add_argument("--calibration-dir", type=Path)
    parser.add_argument("--continuous-fit-repo", type=Path, default=ROOT)
    parser.add_argument("--target-repo", type=Path, default=ROOT)
    parser.add_argument("--frozen-spec", type=Path)
    parser.add_argument("--expected-frozen-sha256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--score-floor", type=float, default=10.0)
    parser.add_argument("--safety-factor", type=float, default=2.0)
    parser.add_argument("--target-fpr", type=float, default=1e-3)
    parser.add_argument("--confidence", type=float, default=.95)
    args = parser.parse_args()
    args.target_repo = args.target_repo.resolve()
    if not math.isfinite(args.score_floor) or args.score_floor<0:
        parser.error("--score-floor must be finite and nonnegative")
    if not math.isfinite(args.safety_factor) or args.safety_factor<1:
        parser.error("--safety-factor must be finite and at least one")
    if not 0<args.target_fpr<1 or not 0<args.confidence<1:
        parser.error("--target-fpr and --confidence must lie in (0,1)")
    return freeze_calibration(args) if args.freeze_cal_only else validate_cached(args)


if __name__ == "__main__":
    sys.exit(main())
