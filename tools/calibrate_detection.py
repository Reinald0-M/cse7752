"""Fit and independently validate pointwise clean-null detection thresholds.

The full production fit is used, including nuisance fitting and its configured
support selection. This script never writes the solver's default certificate.
A failed independent validation only produces a clearly failed candidate.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from scipy.stats import beta


def _utilities():
    path = Path(__file__).with_name("evaluate_development.py")
    spec = importlib.util.spec_from_file_location("_cse7752_development_utilities", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def cp_upper_one_sided(successes, trials, confidence=0.95):
    """Exact one-sided binomial Clopper-Pearson upper confidence limit."""
    if trials < 1:
        return None
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between zero and trials")
    return 1.0 if successes == trials else float(beta.ppf(confidence, successes + 1, trials - successes))


def _fit_batches(solver, counts, energy, config, batch_size, label, folder, util):
    """Same per-spectrum production fit, with durable chunk progress products."""
    chunks = []
    chunk_times = []
    ranges = []
    chunk_dir = folder / "chunks"
    chunk_dir.mkdir()
    started = time.perf_counter()
    for first in range(0, len(counts), batch_size):
        last = min(first + batch_size, len(counts))
        t0 = time.perf_counter()
        fitted = solver.decompose(counts[first:last], energy, config)
        elapsed = time.perf_counter()-t0
        if chunks and list(fitted["elements"]) != list(chunks[0]["elements"]):
            raise RuntimeError("Reported element ordering changed across fit chunks")
        prefix = chunk_dir / f"{first:06d}_{last:06d}"
        util.save_fits(prefix.with_suffix(".npz"), fitted)
        util.write_json(prefix.with_suffix(".json"), {
            "first": first, "last_exclusive": last, "fit_s": elapsed,
            "nuisance": fitted["nuisance"], "metadata": fitted.get("metadata", {})})
        chunks.append(fitted)
        ranges.append([first, last])
        chunk_times.append(elapsed)
        print(f"{label} {last}/{len(counts)}, chunk={elapsed:.2f}s, "
              f"elapsed={time.perf_counter()-started:.2f}s", flush=True)
    combined = {key: np.concatenate([np.asarray(chunk[key]) for chunk in chunks], axis=0)
                for key in ("coef", "stderr", "present", "deviance", "dof")}
    combined["elements"] = list(chunks[0]["elements"])
    combined["nuisance"] = [row for chunk in chunks for row in chunk["nuisance"]]
    combined["metadata"] = {**chunks[0].get("metadata", {}),
        "batching": {"batch_size": batch_size, "chunk_ranges": ranges,
                     "chunk_fit_s": chunk_times, "scientific_configuration_unchanged": True},
        "batch_metadata": [chunk.get("metadata", {}) for chunk in chunks]}
    if all("fitted_counts" in chunk for chunk in chunks):
        combined["fitted_counts"] = np.concatenate([chunk["fitted_counts"] for chunk in chunks])
    return combined


def _run_calibration(args):
    if args.n_cal < 1 or args.n_val < 1:
        raise ValueError("Calibration and validation sample counts must be positive")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.seed_cal == args.seed_val:
        raise ValueError("Calibration and independent validation seeds must differ")
    if not math.isfinite(args.score_floor) or args.score_floor < 0:
        raise ValueError("--score-floor must be finite and nonnegative")
    if not math.isfinite(args.safety_factor) or args.safety_factor < 1:
        raise ValueError("--safety-factor must be finite and at least 1")
    if not 0 < args.target_fpr < 1 or not 0 < args.confidence < 1:
        raise ValueError("Target FPR and confidence must lie strictly between zero and one")
    util = _utilities()
    solver, generator = util.load_components()
    requested = util.read_config(args.config)
    if requested.get("fit_nuisance") is False:
        raise ValueError("Calibration cannot disable production nuisance fitting")
    # Thresholding does not affect the continuous/support fit in this bound
    # source version. It is applied after fitting, so one frozen set of raw
    # scores can validate the selected calibration threshold without refitting.
    requested.update(detection_threshold=args.score_floor, return_fitted=False)
    effective = solver._effective_config(requested)
    if not effective["fit_nuisance"]:
        raise ValueError("Production nuisance fitting must remain enabled")
    pipeline, fingerprint = solver.configuration_fingerprint(effective)
    E, names, T = util.prepare_generation_dictionary()
    snapshot = util.source_snapshot()
    dictionary_hash = util.file_sha256(effective["dictionary_path"])
    metadata = {"schema_version": 1, **snapshot, "dictionary_sha256": dictionary_hash,
                "grid_sha256": util.grid_sha256(E), "config_sha256": fingerprint,
                "pipeline_config": pipeline, "effective_config": effective,
                "distribution": {**util.NULL_DISTRIBUTION,
                    "generation_dictionary_sha256": snapshot["generation_dictionary_sha256"],
                    "generator_sha256": snapshot["generator_sha256"], "grid_sha256": util.grid_sha256(E)},
                "seeds": {"calibration": args.seed_cal, "validation": args.seed_val},
                "sample_counts": {"calibration": args.n_cal, "validation": args.n_val},
                "batch_size": args.batch_size,
                "score_floor": args.score_floor, "safety_factor": args.safety_factor,
                "target_fpr": args.target_fpr,
                "confidence": args.confidence, "default_certificate_written": False,
                "confidence_scope": "pointwise one-sided per element, not simultaneous across elements",
                "guarantee_scope": "declared clean simulation only, not perturbed or real spectra"}
    args.out.mkdir(parents=True, exist_ok=False)
    util.write_json(args.out / "run_manifest.json", {"status": "started", **metadata})
    started = time.perf_counter()
    fits, truths, times, controls = {}, {}, {}, {}
    thresholds = None
    elements = None
    try:
        for label, n, seed in [("calibration", args.n_cal, args.seed_cal),
                               ("validation", args.n_val, args.seed_val)]:
            folder = args.out / label
            folder.mkdir()
            t0 = time.perf_counter()
            generated = generator.make_perturbed(n, seed, energy_keV=E, templates=T, elements=names,
                ranges=util.NULL_DISTRIBUTION["ranges"], control="null", blank_fraction=.2,
                si_absent_fraction=.5, background_shape="smooth", total_range=(1e4, 5e7))
            generation_s = time.perf_counter()-t0
            util.save_inputs(folder / "inputs.npz", generated)
            util.write_json(folder / "generation.json", {"seed": seed, "spec": generated["generation_spec"],
                "nuisance": generated["nuisance"], "background_parameters": generated["background_parameters"]})
            t0 = time.perf_counter()
            fitted = _fit_batches(solver, generated["counts"], E, effective,
                                  args.batch_size, label, folder, util)
            fit_s = time.perf_counter()-t0
            fits[label] = fitted
            # Keep the full truth objects until final threshold evaluation;
            # expected/background arrays are reconstructible and not duplicated
            # in the on-disk calibration score archive.
            truths[label] = {"elements": generated["elements"], "present": generated["present"]}
            controls[label] = {kind: generated["control_kind"].count(kind)
                               for kind in ("blank", "si_absent", "si_present")}
            util.save_fits(folder / "fits.npz", fitted)
            util.write_json(folder / "fitted_nuisance.json", fitted["nuisance"])
            util.write_json(folder / "solver_metadata.json", fitted.get("metadata", {}))
            times[label] = {"generation_s": generation_s, "fit_s": fit_s,
                            "n_converged": sum(bool(row.get("converged", False)) for row in fitted["nuisance"])}
            if label == "calibration":
                elements = list(fitted["elements"])
                calibration_scores = util.raw_scores(fitted)
                calibration_absent = util.aligned_absence(truths[label], elements)
                thresholds = np.full(len(elements), np.nan)
                for j in range(len(elements)):
                    absent_scores = calibration_scores[calibration_absent[:, j], j]
                    if len(absent_scores) and np.isfinite(absent_scores).all():
                        thresholds[j] = np.nextafter(max(args.score_floor, args.safety_factor*float(absent_scores.max())), np.inf)
                # Persist the selected thresholds before validation data are
                # generated or fitted. Validation can never alter this choice.
                util.write_json(args.out / "frozen_thresholds_unvalidated.json", {
                    "status": "frozen_unvalidated", "elements": elements,
                    "thresholds": dict(zip(elements, thresholds.tolist())),
                    "seed_calibration": args.seed_cal, "n_calibration": args.n_cal,
                    "config_sha256": fingerprint,
                    "threshold_rule": "nextafter(max(score_floor, safety_factor * maximum absent calibration raw z), +infinity)"})
            print(f"{label}: {n} spectra, fit={fit_s:.2f}s", flush=True)
            del generated
        if elements != list(fits["validation"]["elements"]):
            raise RuntimeError("Reported element ordering changed across calibration/validation")
        cal_scores = util.raw_scores(fits["calibration"])
        val_scores = util.raw_scores(fits["validation"])
        absent_cal = util.aligned_absence(truths["calibration"], elements)
        absent_val = util.aligned_absence(truths["validation"], elements)
        finite_scores = np.isfinite(cal_scores).all() and np.isfinite(val_scores).all()
        valid_fit_values = all(
            np.isfinite(fitted["coef"]).all() and np.all(np.asarray(fitted["coef"]) >= 0)
            and not np.isnan(fitted["stderr"]).any() and np.all(np.asarray(fitted["stderr"]) > 0)
            for fitted in fits.values())
        detected_cal = cal_scores > thresholds[None, :]
        detected_val = val_scores > thresholds[None, :]
        min_absent_val = math.ceil(math.log1p(-args.confidence)/math.log1p(-args.target_fpr))
        rows = {}
        for j, name in enumerate(elements):
            n_cal = int(absent_cal[:, j].sum()); n_val = int(absent_val[:, j].sum())
            fp_cal = int(np.count_nonzero(detected_cal[:, j] & absent_cal[:, j]))
            fp_val = int(np.count_nonzero(detected_val[:, j] & absent_val[:, j]))
            upper = cp_upper_one_sided(fp_val, n_val, args.confidence)
            enough = n_cal > 0 and n_val >= min_absent_val
            passed = bool(enough and upper is not None and upper <= args.target_fpr
                          and np.isfinite(thresholds[j]))
            rows[name] = {"n_absent_calibration": n_cal, "FP_calibration": fp_cal,
                          "n_absent_validation": n_val, "FP_validation": fp_val,
                          "empirical_FPR_validation": fp_val/n_val if n_val else None,
                          "one_sided_CP_upper": upper, "enough_validation_samples": enough,
                          "passed": passed}
        source_unchanged = util.source_snapshot() == snapshot
        dictionary_unchanged = util.file_sha256(effective["dictionary_path"]) == dictionary_hash
        passed = bool(rows and finite_scores and valid_fit_values and source_unchanged and dictionary_unchanged
                      and all(row["passed"] for row in rows.values()))
        certificate = {**metadata, "status": "validated_clean_null" if passed else "failed_candidate",
                       "elements": elements,
                       "thresholds": dict(zip(elements, thresholds.tolist())),
                       "threshold_rule": "nextafter(max(score_floor, safety_factor * maximum absent calibration raw z), +infinity)",
                       "actual_control_counts": controls,
                       "validation": {"per_element": rows, "min_absent_validation_for_zero_FP": min_absent_val,
                           "all_scores_finite": bool(finite_scores), "source_unchanged": source_unchanged,
                           "all_fit_values_valid": bool(valid_fit_values),
                           "dictionary_unchanged": dictionary_unchanged},
                       "timing": times, "total_runtime_s": time.perf_counter()-started}
        np.savez_compressed(args.out / "raw_scores_and_absence.npz", elements=np.asarray(elements, dtype=str),
            calibration_raw_z=cal_scores, validation_raw_z=val_scores, calibration_absent=absent_cal,
            validation_absent=absent_val, thresholds=thresholds,
            calibration_present_candidate=detected_cal, validation_present_candidate=detected_val)
        name = "validated_clean_null_candidate.json" if passed else "failed_candidate.json"
        util.write_json(args.out / name, certificate)
        util.write_json(args.out / "run_manifest.json", {"status": "completed", **metadata,
            "candidate_status": certificate["status"], "candidate_file": name,
            "total_runtime_s": time.perf_counter()-started, "timing": times})
        print(f"{certificate['status']}: {args.out/name}", flush=True)
        return 0 if passed else 1
    except BaseException as exc:
        util.write_json(args.out / "run_manifest.json", {"status": "failed", **metadata,
            "total_runtime_s": time.perf_counter()-started, "exception": repr(exc),
            "traceback": traceback.format_exc()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-cal", type=int, default=4000)
    parser.add_argument("--n-val", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed-cal", type=int, default=901002)
    parser.add_argument("--seed-val", type=int, default=901003)
    parser.add_argument("--score-floor", type=float, default=10.0)
    parser.add_argument("--safety-factor", type=float, default=2.0,
                        help="Conservative multiplier fixed before calibration/validation; independent validation still determines success")
    parser.add_argument("--target-fpr", type=float, default=1e-3)
    parser.add_argument("--confidence", type=float, default=.95)
    parser.add_argument("--config", type=Path)
    return _run_calibration(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
