"""Record independent development experiments without importing the referee.

All outputs go to a new directory.  This runner uses the opt-in development
generator, not acceptance_eval.py. Historical results are never loaded as scores.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GENERATION_DICTIONARY = ROOT / "data/txrf-bruker-standards/txrf_std_data.csv"
GENERATION_EXCLUSIONS = {
    "Rh": "FINDINGS D4a: measured Rh_L standard is dominated by a Cl-like contamination peak",
    "Ru": "FINDINGS D4a: measured Ru_L standard is dominated by a Cl-like contamination peak",
}
NULL_DISTRIBUTION = {
    "name": "independent_clean_null_controls_v1",
    "control": "null", "blank_fraction": 0.2, "si_absent_fraction": 0.5,
    "si_present_fraction": 0.3, "background_shape": "smooth",
    "background_definition": "three positive super-Gaussian bumps plus positive floor; generator implementation",
    "total_range": [10000.0, 50000000.0],
    "ranges": {"offset_keV": 0.0, "gain": 0.0, "sigma64_keV": 0.0,
               "fano_a_fraction": 0.5, "escape_frac": 0.0, "tail_frac": 0.0,
               "background_fraction": [0.005, 0.05], "background_width_keV": [1.5, 4.0]},
    "excluded_true_elements": GENERATION_EXCLUSIONS,
    "scope": "declared clean simulation distribution only; not perturbed or real spectra",
}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grid_sha256(energy):
    return hashlib.sha256(np.asarray(energy, dtype="<f8").tobytes()).hexdigest()


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(_json_value(value), indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_components():
    return (_load_module(ROOT / "src/poisson_decomp.py", "_cse7752_development_solver"),
            _load_module(ROOT / "src/synthetic-gen.py", "_cse7752_development_generator"))


def read_config(path):
    if path:
        source = Path(path)
        if source.suffix.lower() in {".yaml", ".yml"}:
            import yaml
            value = yaml.safe_load(source.read_text())
        else:
            value = json.loads(source.read_text())
    else:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("--config must contain a JSON/YAML mapping")
    if "solver" in value:
        value = value["solver"]
        if not isinstance(value, dict):
            raise ValueError("A dataset configuration's solver child must be a mapping")
    value = dict(value)
    # Configuration files are portable within the project, even when this CLI is
    # invoked by an absolute path from another working directory.
    for key in ("dictionary_path", "calibration_path"):
        if value.get(key) is not None and not Path(value[key]).is_absolute():
            value[key] = str(ROOT / value[key])
    return value


def source_snapshot(solver=None):
    """Record the entry plus actual physical core/response dependencies.

    Entry release/profile constants are provenance, not part of the physical
    component digest. Publishing a profile later cannot disguise a changed
    calibrated numerical core. Paths are project-relative where possible.
    """
    if solver is None:
        solver = _load_module(ROOT/"src/poisson_decomp.py", "_cse7752_snapshot_entry")
    core = getattr(solver, "_CORE", solver)
    entry_path = ROOT/"src/poisson_decomp.py"
    core_path = Path(getattr(solver, "_CORE_PATH", core.__file__)).resolve()
    core_src = Path(getattr(core, "SRC", core_path.parent)).resolve()
    if hasattr(core, "_forward"):
        forward = core._forward()
        forward_path = Path(forward.__file__).resolve()
        base_forward_path = Path(getattr(forward, "BASE_FORWARD_PATH", core_src/"forward_model.py")).resolve()
    else:
        forward_path = core_src/("forward_model_phase2.py" if (core_src/"forward_model_phase2.py").exists()
                                  else "forward_model.py")
        base_forward_path = core_src/"forward_model.py"
    paths = {"entry": entry_path, "core": core_path, "forward": forward_path,
             "base_forward": base_forward_path, "generator": ROOT/"src/synthetic-gen.py",
             "generation_dictionary": GENERATION_DICTIONARY}
    result = {key+"_sha256": file_sha256(path) for key, path in paths.items()}
    # Kept for existing report readers; the calibrated physical core has its own
    # core_sha256 rather than being conflated with this entry-source alias.
    result["solver_sha256"] = result["entry_sha256"]
    for label, name in [("phase2_core", "poisson_decomp_phase2_core.py"),
                         ("phase2_forward", "forward_model_phase2.py")]:
        path = core_src/name
        if path.exists():
            paths[label] = path
            result[label+"_sha256"] = file_sha256(path)
    physical = {key: result[key] for key in ("core_sha256", "forward_sha256", "base_forward_sha256")}
    result["physical_model_sha256"] = hashlib.sha256(
        json.dumps(physical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    def locator(path):
        try:
            return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            return str(Path(path).resolve())
    result["source_paths"] = {key: locator(path) for key, path in paths.items()}
    result["source_snapshot_schema_version"] = 2
    return result


def prepare_generation_dictionary():
    """Fixed original reference, even when the fitted dictionary is later split.

    This keeps development inputs comparable across stages and introduces no
    invented K/L/M series ratios. Exclusions have the pre-existing physical
    contamination evidence above; all reported solver elements are still scored.
    """
    frame = pd.read_csv(GENERATION_DICTIONARY)
    pairs = []
    for col in frame.columns:
        try:
            pairs.append((float(str(col).replace(" keV", "")), col))
        except ValueError:
            continue
    pairs.sort()
    energy = np.asarray([x[0] for x in pairs])
    raw = frame[[x[1] for x in pairs]].to_numpy(float)
    names = frame.iloc[:, 0].astype(str).tolist()
    if len(energy) < 2 or not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("Generation dictionary has invalid counts or energy columns")
    area = raw.sum(1)
    keep = np.array([name not in GENERATION_EXCLUSIONS for name in names]) & (area > 0)
    return energy, [name for name, used in zip(names, keep) if used], raw[keep] / area[keep, None]


def save_inputs(path, generated):
    np.savez_compressed(path, counts=generated["counts"],
        energy_keV=generated["energy_keV"], elements=np.asarray(generated["elements"], dtype=str),
        coef_pre_response=generated["coef_pre_response"], coef_retained=generated["coef_retained"],
        present=generated["present"], control_kind=np.asarray(generated["control_kind"], dtype=str),
        target_total_counts=generated["target_total_counts"])


def raw_scores(fitted):
    coef = np.asarray(fitted["coef"], dtype=float)
    stderr = np.asarray(fitted["stderr"], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = coef / stderr
    # A zero contribution with an infinite or zero SE carries no detection
    # evidence. A positive contribution with zero/invalid SE remains invalid.
    score[(coef == 0) & ~np.isfinite(score)] = 0.0
    return score


def save_fits(path, fitted, *, scores=None, thresholded_present=None):
    fields = {key: np.asarray(fitted[key]) for key in ("coef", "stderr", "present", "deviance", "dof")}
    fields["elements"] = np.asarray(fitted["elements"], dtype=str)
    fields["raw_z"] = raw_scores(fitted) if scores is None else scores
    if "fitted_counts" in fitted:
        fields["fitted_counts"] = fitted["fitted_counts"]
    if thresholded_present is not None:
        fields["present_candidate_threshold"] = thresholded_present
    np.savez_compressed(path, **fields)


def aligned_absence(generated, fitted_elements):
    truth_index = {name: j for j, name in enumerate(generated["elements"])}
    present = np.asarray(generated["present"], dtype=bool)
    return np.stack([~present[:, truth_index[name]] if name in truth_index
                     else np.ones(len(present), dtype=bool) for name in fitted_elements], axis=1)


def score_development(generated, fitted):
    truth_names = list(generated["elements"])
    fitted_names = list(fitted["elements"])
    all_names = list(dict.fromkeys(truth_names + fitted_names))
    index = {name: j for j, name in enumerate(all_names)}
    n = len(generated["counts"])
    truth = np.zeros((n, len(all_names)), dtype=bool)
    detected = np.zeros_like(truth)
    pre = np.zeros_like(truth, dtype=float)
    retained = np.zeros_like(pre)
    estimates = np.zeros_like(pre)
    for j, name in enumerate(truth_names):
        col = index[name]
        truth[:, col] = generated["present"][:, j]
        pre[:, col] = generated["coef_pre_response"][:, j]
        retained[:, col] = generated["coef_retained"][:, j]
    for j, name in enumerate(fitted_names):
        col = index[name]
        detected[:, col] = fitted["present"][:, j]
        estimates[:, col] = fitted["coef"][:, j]
    include = np.array([name != "Si" for name in all_names])
    tp = int(np.count_nonzero((truth & detected)[:, include]))
    fp = int(np.count_nonzero((~truth & detected)[:, include]))
    fn = int(np.count_nonzero((truth & ~detected)[:, include]))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    result = {"precision": precision, "recall": recall,
              "F1": 2 * precision * recall / max(precision + recall, 1e-300),
              "FP_per_spectrum": fp / max(n, 1), "TP": tp, "FP": fp, "FN": fn,
              "n": n, "excluded_from_scoring": ["Si"]}
    share = pre / np.maximum(pre.sum(1, keepdims=True), 1e-300)
    for lo, hi, key in [(0, .02, "recall_trace_lt2pct"), (.02, .1, "recall_minor_2to10pct"),
                         (.1, np.inf, "recall_major_ge10pct")]:
        mask = truth & (share >= lo) & (share < hi) & include[None, :]
        result[key] = int(np.count_nonzero(mask & detected)) / max(int(mask.sum()), 1)
    coefficient_mask = truth & (retained > 0) & include[None, :]
    misses_as_zero = np.where(detected, estimates, 0.0)
    absolute = np.abs(misses_as_zero[coefficient_mask] - retained[coefficient_mask])
    reference = retained[coefficient_mask]
    result.update({
        "coef_relative_l1_missed_as_zero": float(absolute.sum() / reference.sum()) if len(reference) else None,
        "coef_median_relative_error_missed_as_zero": float(np.median(absolute/reference)) if len(reference) else None,
        "coef_components_scored": int(coefficient_mask.sum()),
        "unobservable_true_components": int((truth & (retained <= 0) & include[None, :]).sum()),
        "coefficient_error_convention": "observed-window truth; undetected or unreported estimates set to zero; every positive truth retained",
        "abundance_bin_convention": "pre-response elemental signal count share",
        "median_deviance_per_dof": float(np.median(np.asarray(fitted["deviance"])/np.asarray(fitted["dof"]))),
        "n_converged": sum(bool(row.get("converged", False)) for row in fitted["nuisance"]),
    })
    return result


def _run_development(args):
    if args.n < 1:
        raise ValueError("--n must be positive")
    solver, generator = load_components()
    config = read_config(args.config)
    config["return_fitted"] = True
    effective = solver._effective_config(config)
    pipeline, fingerprint = solver.configuration_fingerprint(effective)
    energy, names, templates = prepare_generation_dictionary()
    snapshot = source_snapshot(solver)
    metadata = {**snapshot, "dictionary_sha256": file_sha256(effective["dictionary_path"]),
                "grid_sha256": grid_sha256(energy), "config_sha256": fingerprint,
                "pipeline_config": pipeline, "effective_config": effective,
                "python": sys.version, "platform": platform.platform(),
                "thread_environment": {key: os.environ.get(key) for key in
                    ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "JAX_PLATFORMS")},
                "generator_dictionary": str(GENERATION_DICTIONARY),
                "generation_exclusions": GENERATION_EXCLUSIONS,
                "purpose": "independent development, not acceptance harness", "n_per_scenario": args.n,
                "input_config_path": str(args.config) if args.config else None,
                "input_config_sha256": file_sha256(args.config) if args.config else None}
    seeds = [int(child.generate_state(1, dtype=np.uint32)[0])
             for child in np.random.SeedSequence(args.seed).spawn(3)]
    metadata.update(seed=args.seed, derived_seeds=dict(zip(("S0", "S1", "S2"), seeds)))
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "run_manifest.json", {"status": "started", **metadata})
    scenarios = {
        "S0": dict(NULL_DISTRIBUTION["ranges"]),
        "S1": {**NULL_DISTRIBUTION["ranges"], "offset_keV": .015, "sigma64_keV": .025,
               "escape_frac": .01},
        "S2": {"offset_keV": [-.025, .025], "gain": [-.003, .003],
               "sigma64_keV": [0., .035], "fano_a_fraction": .5,
               "escape_frac": [0., .02], "tail_frac": [0., .03],
               "background_fraction": [.005, .05], "background_width_keV": [1.5, 4.]},
    }
    report = {}
    started = time.perf_counter()
    try:
        for (scenario, ranges), seed in zip(scenarios.items(), seeds):
            target = args.out / scenario
            target.mkdir()
            t0 = time.perf_counter()
            generated = generator.make_perturbed(args.n, seed, energy_keV=energy, elements=names,
                templates=templates, ranges=ranges, control="mixture", background_shape="smooth")
            generation_s = time.perf_counter() - t0
            save_inputs(target / "inputs.npz", generated)
            np.savez_compressed(target / "expected_counts.npz", expected=generated["expected"],
                                background=generated["background"])
            write_json(target / "generation.json", {"seed": seed, "spec": generated["generation_spec"],
                "nuisance": generated["nuisance"], "background_parameters": generated["background_parameters"]})
            t0 = time.perf_counter()
            fitted = solver.decompose(generated["counts"], energy, effective)
            runtime_s = time.perf_counter() - t0
            save_fits(target / "fits.npz", fitted)
            write_json(target / "fitted_nuisance.json", fitted["nuisance"])
            write_json(target / "solver_metadata.json", fitted.get("metadata", {}))
            report[scenario] = {**score_development(generated, fitted),
                                "runtime_s": runtime_s, "generation_runtime_s": generation_s, "seed": seed}
            write_json(target / "metrics.json", report[scenario])
            print(f"{scenario}: F1={report[scenario]['F1']:.4f}, FP/spectrum={report[scenario]['FP_per_spectrum']:.4f}, fit={runtime_s:.2f}s", flush=True)
        if source_snapshot(solver) != snapshot:
            raise RuntimeError("Source or generation dictionary changed during development run")
        if file_sha256(effective["dictionary_path"]) != metadata["dictionary_sha256"]:
            raise RuntimeError("Fitted dictionary changed during development run")
        write_json(args.out / "development_report.json", report)
        write_json(args.out / "run_manifest.json", {"status": "completed", **metadata,
                   "total_runtime_s": time.perf_counter()-started})
        return 0
    except BaseException as exc:
        write_json(args.out / "run_manifest.json", {"status": "failed", **metadata,
            "total_runtime_s": time.perf_counter()-started, "exception": repr(exc),
            "traceback": traceback.format_exc()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=902001)
    parser.add_argument("--config", type=Path, help="JSON/YAML mapping or solver child; paths are project-relative")
    return _run_development(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
