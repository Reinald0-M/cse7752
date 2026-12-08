#!/usr/bin/env python3
"""Record full-cohort real spectra fits without altering any source or input data.

Presence calls on these spectra remain provisional: their complete composition
is unknown, and detecting the Ga internal standard does not validate all other
components. Saved raw_z arrays permit later threshold changes without refitting
the frozen model. This script is reusable with either reconstructed dictionary.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASETS = (("nist-1640a-restr.csv", 9, True),
            ("nist-1643f-restr.csv", 9, True),
            ("train_raw.csv", 138, False))
INTERPRETATION = {
    "complete_real_composition_known": False,
    "Ga_interpretation": "Ga detection checks the internal standard only; it does not validate all components or concentrations.",
    "presence_interpretation": "Provisional real-data detection; neither an explicit threshold nor clean-null calibration establishes real-data false-positive control.",
    "rethresholding": "Use raw_z > a scalar or element-matched threshold vector to change presence without refitting this frozen model.",
    "convergence_interpretation": "The solver convergence flag is an optimizer diagnostic, not proof of a global optimum or a correct physical mean model.",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)  # preserve nonfinite diagnostics explicitly, not as invalid JSON
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_solver(repo: Path):
    name = "_cse7752_real_evaluation_solver"
    spec = importlib.util.spec_from_file_location(name, repo / "src/poisson_decomp.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def energy_columns(frame: pd.DataFrame):
    columns = []
    for column in frame.columns:
        try:
            columns.append((float(str(column).replace(" keV", "")), column))
        except ValueError:
            continue
    columns.sort()
    if len(columns) < 2:
        raise ValueError("Dataset has fewer than two energy columns")
    return np.array([energy for energy, _ in columns]), [column for _, column in columns]


def signed_deviance_residual(observed: np.ndarray, fitted: np.ndarray) -> np.ndarray:
    """Signed sqrt of per-bin Poisson deviance, matching the solver's 1e-12 floor."""
    safe = np.maximum(fitted, 1e-12)
    terms = safe - observed
    positive = observed > 0
    terms[positive] += observed[positive] * (np.log(observed[positive]) - np.log(safe[positive]))
    return np.sign(observed - fitted) * np.sqrt(2 * np.maximum(terms, 0))


def source_state(repo: Path, config: dict, solver=None) -> dict:
    state = {"solver": repo / "src/poisson_decomp.py",
             "forward_model": repo / "src/forward_model.py",
             "evaluation_script": Path(__file__).resolve(),
             "dictionary": Path(config["dictionary_path"]).resolve()}
    if solver is not None and hasattr(solver, "_CORE_PATH"):
        state["solver_core"] = Path(solver._CORE_PATH)
        state["response_extension"] = Path(solver._CORE._forward().__file__)
        profile_path = getattr(solver, "_EMPIRICAL_CONFIG_PATH", None)
        profile_kind = "empirical_profile"
        if profile_path is None:
            profile_path = getattr(solver, "_EXPERIMENTAL_CONFIG_PATH", None)
            profile_kind = "experimental_profile"
        if profile_path is not None:
            profile = Path(profile_path)
            if config.get("detection_threshold") is None and not config.get("calibration_path") and profile.is_file():
                state[profile_kind] = profile
    return {key: {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)}
            for key, path in state.items()}


def assert_sources_unchanged(state: dict) -> None:
    for name, entry in state.items():
        path = Path(entry["path"])
        if not path.is_file() or sha256(path) != entry["sha256"]:
            raise RuntimeError(f"Frozen evaluation source changed during execution: {name}")


def git_state(repo: Path) -> dict:
    def git(*arguments):
        return subprocess.check_output(["git", "-C", str(repo), *arguments], stderr=subprocess.DEVNULL).decode().strip()
    try:
        return {"commit": git("rev-parse", "HEAD"),
                "status_porcelain": git("status", "--porcelain", "--untracked-files=normal")}
    except subprocess.CalledProcessError:
        return {"commit": None, "status_porcelain": None}


def representative_plot_rows(rows):
    selected, seen = [], set()
    for index, row in enumerate(rows):
        key = str(row.get("sample", row.get("sample_id", index)))
        if key not in seen:
            seen.add(key)
            selected.append(index)
        if len(selected) == 3:
            break
    return selected


def plot_first_three(energy, observed, fitted, residual, reduced_deviance, row_metadata, directory, dataset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(exist_ok=False)
    for index in representative_plot_rows(row_metadata):
        sample = row_metadata[index].get("sample", row_metadata[index].get("sample_id", index))
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
        axes[0].plot(energy, observed[index], color="black", lw=.8, label="Observed raw counts")
        axes[0].plot(energy, fitted[index], color="#b5743d", lw=.9, label="Fitted mean counts")
        axes[0].set_ylabel("Counts per channel")
        axes[0].set_title(f"{dataset} | row {index} | sample {sample} | D/dof={reduced_deviance[index]:.3f}")
        axes[0].legend(fontsize=8)
        axes[1].plot(energy, residual[index], color="#234b68", lw=.8)
        axes[1].axhline(0, color="0.5", lw=.6)
        axes[1].set(xlabel="Energy (keV)", ylabel="Signed deviance\nresidual")
        for ax in axes:
            ax.grid(alpha=.15)
        fig.text(.01, .012, "Complete composition unknown; detections provisional. Ga alone does not validate all components.", fontsize=8)
        fig.tight_layout(rect=(0, .04, 1, 1))
        fig.savefig(directory / f"row_{index:04d}.png", dpi=150)
        plt.close(fig)


def evaluate(repo: Path, config_path: Path, out: Path) -> dict:
    repo = repo.resolve()
    config_path = config_path.resolve()
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation: {out}")
    original_config_bytes = config_path.read_bytes()
    if config_path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        supplied_config = yaml.safe_load(original_config_bytes)
    else:
        supplied_config = json.loads(original_config_bytes)
    if isinstance(supplied_config, dict) and "solver" in supplied_config:
        supplied_config = supplied_config["solver"]
    if not isinstance(supplied_config, dict):
        raise ValueError("Configuration must be a JSON object")
    solver = load_solver(repo)
    config = solver._effective_config(supplied_config)
    config["return_fitted"] = True
    for field in ("dictionary_path", "calibration_path"):
        if config.get(field):
            path = Path(config[field])
            config[field] = str(path.resolve() if path.is_absolute() else (repo / path).resolve())
    frozen = source_state(repo, config, solver)
    scientific_config, fingerprint = solver.configuration_fingerprint(config)
    encoded_config = json.dumps(jsonable(config), sort_keys=True, separators=(",", ":")).encode()
    started = time.perf_counter()
    summary = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
               "implementation": "reconstructed", "interpretation": INTERPRETATION,
               "config_source": str(config_path),
               "config_input_sha256": hashlib.sha256(original_config_bytes).hexdigest(),
               "config_effective_sha256": hashlib.sha256(encoded_config).hexdigest(),
               "scientific_config_sha256": fingerprint, "scientific_config": scientific_config,
               "sources": frozen, "git": git_state(repo), "python": sys.version,
               "python_executable": sys.executable, "platform": platform.platform(),
               "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
               "nonfinite_json_values_encoded_as_strings": True, "datasets": {}}
    out.mkdir(parents=True, exist_ok=False)
    (out / "configuration_input.json").write_bytes(original_config_bytes)
    write_json(out / "configuration_effective.json", config)
    certificate = Path(config["calibration_path"]) if config.get("calibration_path") else repo / "configs/detection_phase2.json"
    if config.get("detection_threshold") is None and certificate.is_file():
        certificate_bytes = certificate.read_bytes()
        (out / "calibration_snapshot.json").write_bytes(certificate_bytes)
        summary["calibration_certificate"] = {"source": str(certificate),
                                               "sha256": hashlib.sha256(certificate_bytes).hexdigest()}
    else:
        summary["calibration_certificate"] = None
    write_json(out / "summary.json", summary)
    try:
        for filename, expected_n, make_plots in DATASETS:
            source = repo / "data/txrf-real-world" / filename
            source_hash = sha256(source)
            frame = pd.read_csv(source)
            if len(frame) != expected_n:
                raise ValueError(f"{filename}: expected the complete {expected_n}-spectrum cohort; found {len(frame)}")
            energy, columns = energy_columns(frame)
            observed = frame[columns].to_numpy(float)
            row_metadata = frame.drop(columns=columns).to_dict(orient="records")
            directory = out / source.stem
            directory.mkdir(exist_ok=False)
            write_json(directory / "rows.json", row_metadata)
            with (directory / "input_snapshot.npz").open("xb") as stream:
                np.savez_compressed(stream, observed=observed, energy_keV=energy)
            before = time.perf_counter()
            result = solver.decompose(observed, energy, config)
            elapsed = time.perf_counter() - before
            assert_sources_unchanged(frozen)
            if sha256(source) != source_hash:
                raise RuntimeError(f"Dataset changed during fitting: {filename}")
            fitted = np.asarray(result["fitted_counts"], dtype=float)
            coef = np.asarray(result["coef"], dtype=float)
            stderr = np.asarray(result["stderr"], dtype=float)
            deviance = np.asarray(result["deviance"], dtype=float)
            dof = np.asarray(result["dof"], dtype=float)
            if fitted.shape != observed.shape or np.any(~np.isfinite(fitted)) or np.any(fitted < 0):
                raise ValueError(f"{filename}: solver returned invalid fitted counts")
            if np.any(dof <= 0) or np.any(~np.isfinite(dof)) or np.any(~np.isfinite(deviance)):
                raise ValueError(f"{filename}: solver returned invalid deviance/dof")
            raw_z = np.divide(coef, stderr, out=np.zeros_like(coef),
                              where=np.isfinite(stderr) & (stderr > 0))
            residual = signed_deviance_residual(observed, fitted)
            present = np.asarray(result["present"], dtype=bool)
            elements = list(result["elements"])
            with (directory / "fit_arrays.npz").open("xb") as stream:
                np.savez_compressed(stream, observed=observed, energy_keV=energy, fitted=fitted,
                                    coef=coef, stderr=stderr, raw_z=raw_z, present=present,
                                    deviance=deviance, dof=dof, elements=np.asarray(elements, dtype=str),
                                    signed_deviance_residual=residual)
            write_json(directory / "nuisance.json", result["nuisance"])
            write_json(directory / "solver_metadata.json", result.get("metadata", {}))
            converged = np.array([bool(row.get("converged", False)) for row in result["nuisance"]])
            ga_rate = float(present[:, elements.index("Ga")].mean()) if "Ga" in elements else 0.
            dataset_summary = {"source": str(source), "source_sha256": source_hash,
                               "n": len(frame), "n_bins": len(energy), "n_elements": len(elements),
                               "energy_sha256": hashlib.sha256(np.asarray(energy, dtype="<f8").tobytes()).hexdigest(),
                               "fit_wall_seconds": elapsed,
                               "runtime_scope": "decompose call including any first-grid JIT compilation; excludes input IO and plotting",
                               "median_deviance_per_dof": float(np.median(deviance / dof)),
                               "median_n_detected_per_spectrum": float(np.median(present.sum(axis=1))),
                               "Ga_detect_rate": ga_rate, "Ga_in_candidate_elements": "Ga" in elements,
                               "Ga_internal_standard_check_applicable": make_plots,
                               "n_converged": int(converged.sum()), "n_not_converged": int((~converged).sum()),
                               "convergence_rate": float(converged.mean()),
                               "presence_status": "provisional_real_data_detection",
                               "solver_calibration_status": result.get("metadata", {}).get("calibration_status"),
                               "calibration_grid_matches": result.get("metadata", {}).get("calibration_grid_matches"),
                               "residual_deviance_sum_max_abs_difference": float(np.max(np.abs((residual ** 2).sum(axis=1) - deviance))),
                               "plot_rows": representative_plot_rows(row_metadata) if make_plots else [],
                               "sources": frozen, "config_effective_sha256": summary["config_effective_sha256"],
                               "scientific_config_sha256": fingerprint, "interpretation": INTERPRETATION}
            write_json(directory / "metadata.json", dataset_summary)
            if make_plots:
                plot_first_three(energy, observed, fitted, residual, deviance / dof,
                                 row_metadata, directory / "plots", source.stem)
            dataset_summary["fit_arrays_sha256"] = sha256(directory / "fit_arrays.npz")
            summary["datasets"][filename] = dataset_summary
            write_json(out / "summary.json", summary)
            print(json.dumps({"dataset": filename, "n": len(frame),
                              "median_D_per_dof": dataset_summary["median_deviance_per_dof"],
                              "median_n_detected": dataset_summary["median_n_detected_per_spectrum"],
                              "Ga_detect_rate": ga_rate, "n_converged": int(converged.sum()),
                              "fit_wall_seconds": elapsed, "presence": "provisional"}), flush=True)
        assert_sources_unchanged(frozen)
        summary["status"] = "completed"
    except BaseException as error:
        summary.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        summary["total_wall_seconds"] = time.perf_counter() - started
        summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, required=True,
                        help="JSON configuration; relative dictionary/calibration paths resolve against --repo")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.repo, args.config, args.out)


if __name__ == "__main__":
    main()
