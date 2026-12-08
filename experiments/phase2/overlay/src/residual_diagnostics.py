#!/usr/bin/env python3
"""Describe structured residuals in saved real-data fits; never modify a model.

Energy coincidences are ambiguous diagnostic hypotheses, not identified elements.
Optional Gaussian-bump improvements hold every existing fitted component fixed.
The supplied line table is used for energies only, never invented line strengths.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
LINE_FIELDS = ("Ka1", "Ka2", "Kb1", "La1", "Lb1", "Lb2", "Lg1", "Ma1")
SI_ESCAPE_KEV = 1.740  # task/forward-model convention, not a fitted reference value
DATASETS = (("nist-1640a-restr", 9), ("nist-1643f-restr", 9), ("train_raw", 138))
DEFAULTS = {"smoothing_keV": .02, "peak_separation_keV": .08, "peaks_per_sign": 5,
            "match_tolerance_keV": .08, "max_matches": 12, "strong_peak_top_n": 8,
            "anchor_merge_keV": .05, "pair_window_keV": .20,
            "conditional_bump_fit": False, "bump_sigma_keV": None}
INTERPRETATION = {
    "purpose": "Residual diagnostics only; no atom is included in the fit automatically.",
    "line_matching": "Energy coincidence does not establish elemental presence; multiple emissions, escape features and sum positions can overlap.",
    "strengths": "No reference line strengths, concentrations, sensitivities or certified values are inferred from this energy table.",
    "structured_residual": "Gaussian smoothing and local maxima are descriptive choices, not calibrated z-scores or p-values.",
    "sum_positions": "Sums use a bounded list of strong observed/fitted spectral maxima. These anchors can include unresolved lines or background features and are not proved physical emission lines.",
    "paired_lobes": "Nearby opposite-sign lobes suggest possible position/width/tail/background mismatch; the cause is not uniquely established.",
    "cohort_profile": "Cohort features use the median signed residual across every supplied spectrum. This is descriptive for a potentially heterogeneous cohort.",
    "bump_fit": "A nonnegative unit-area Gaussian with explicitly chosen arbitrary diagnostic width is added to a fixed fitted mean. Conditional deviance drops are not additive, a significance test, physical line strengths, or evidence that a model change is accepted.",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_lines(table, provenance):
    provenance_data = json.loads(Path(provenance).read_text())
    digest = sha256(table)
    if digest != provenance_data.get("copied_sha256") or digest != provenance_data.get("source_sha256"):
        raise ValueError("Line table no longer matches its exact-copy source provenance")
    catalog, missing, si_edge = [], 0, None
    with Path(table).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row["element"] == "Si" and row.get("K_edge"):
            si_edge = float(row["K_edge"])
        for line in LINE_FIELDS:
            value = row.get(line, "")
            if not value:
                missing += 1
                continue
            energy = float(value)
            if not np.isfinite(energy) or energy <= 0:
                raise ValueError("Provided line energies must be positive and finite when present")
            catalog.append({"kind": "emission", "element": row["element"], "line": line,
                            "energy_keV": energy, "energy_source": "provided_xraylib_table"})
    if si_edge is None or not np.isfinite(si_edge):
        raise ValueError("Si K edge is missing from the provided energy table")
    escape = [{**line, "kind": "Si_escape", "parent_energy_keV": line["energy_keV"],
               "energy_keV": line["energy_keV"] - SI_ESCAPE_KEV,
               "energy_source": "provided_line_energy_minus_task_Si_escape_shift"}
              for line in catalog if line["energy_keV"] > si_edge]
    return catalog + escape, {"line_table_sha256": digest, "provenance": provenance_data,
                              "table_rows": len(rows), "emission_energies": len(catalog),
                              "missing_energy_fields_not_filled": missing, "Si_K_edge_keV": si_edge,
                              "Si_escape_shift_keV": SI_ESCAPE_KEV, "rates_used": False}


def signed_residual(observed, fitted):
    safe = np.maximum(fitted, 1e-12)
    terms = safe - observed
    positive = observed > 0
    terms[positive] += observed[positive] * (np.log(observed[positive]) - np.log(safe[positive]))
    return np.sign(observed - fitted) * np.sqrt(2 * np.maximum(terms, 0))


def poisson_deviance(observed, mean):
    return float(np.square(signed_residual(observed, mean)).sum())


def positive_bump(observed, fitted, energy, center, sigma):
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Diagnostic bump sigma must be explicitly positive")
    basis = np.exp(-.5 * ((energy - center) / sigma) ** 2)
    basis /= basis.sum()
    mean = np.maximum(fitted, 1e-12)
    def gradient(amplitude):
        return float(np.sum(basis * (1 - observed / (mean + amplitude * basis))))
    if gradient(0.) >= 0:
        amplitude = 0.
    else:
        upper = max(float(observed.sum()), 1.)
        # Unit-area basis gives gradient(upper)>=0 when upper>=total observed counts.
        amplitude = float(brentq(gradient, 0., upper, xtol=1e-8, rtol=1e-12))
    drop = max(0., poisson_deviance(observed, mean) - poisson_deviance(observed, mean + amplitude * basis))
    return {"arbitrary_diagnostic_sigma_keV": float(sigma), "amplitude_window_counts": amplitude,
            "conditional_deviance_drop": drop, "other_components_refitted": False,
            "not_a_significance_test": True, "not_a_physical_line_strength": True}


def maxima(profile, distance):
    indices = list(find_peaks(profile, distance=max(int(distance), 1))[0])
    if profile[0] > profile[1]:
        indices.append(0)
    if profile[-1] > profile[-2]:
        indices.append(len(profile) - 1)
    return sorted(set(indices))


def smooth(values, sigma_bins):
    return gaussian_filter1d(values, sigma_bins, axis=-1, mode="nearest") if sigma_bins > 0 else np.array(values, copy=True)


def strong_anchors(observed, fitted, energy, config):
    step = float(energy[1] - energy[0])
    candidates = []
    for origin, profile in (("observed", observed), ("fitted", fitted)):
        profile = smooth(profile, config["smoothing_keV"] / step)
        for index in maxima(profile, round(config["peak_separation_keV"] / step)):
            if energy[index] > 0 and profile[index] > 0:
                candidates.append({"energy_keV": float(energy[index]), "smoothed_counts": float(profile[index]),
                                   "origins": [origin], "channel_index": int(index)})
    candidates.sort(key=lambda row: (-row["smoothed_counts"], row["energy_keV"], row["origins"][0]))
    kept = []
    for row in candidates:
        duplicate = next((old for old in kept if abs(old["energy_keV"] - row["energy_keV"]) <= config["anchor_merge_keV"]), None)
        if duplicate is not None:
            duplicate["origins"] = sorted(set(duplicate["origins"] + row["origins"]))
        elif len(kept) < config["strong_peak_top_n"]:
            kept.append(row)
    return kept


def sum_positions(anchors):
    return [{"kind": "sum_of_spectral_maxima", "element": None, "line": None,
             "energy_keV": first["energy_keV"] + second["energy_keV"],
             "anchor_a": first, "anchor_b": second,
             "energy_source": "sum_of_two_measured_or_fitted_spectral_maxima"}
            for i, first in enumerate(anchors) for second in anchors[i:]]


def match_energy(energy, candidates, tolerance, maximum):
    matches = [{**row, "delta_keV": float(energy - row["energy_keV"])}
               for row in candidates if abs(energy - row["energy_keV"]) <= tolerance]
    matches.sort(key=lambda row: (abs(row["delta_keV"]), row["kind"], row.get("element") or "", row.get("line") or ""))
    return matches[:maximum], len(matches)


def profile_peaks(profile, energy, candidates, anchors, config, *, observed=None, fitted=None):
    step = float(energy[1] - energy[0])
    filtered = smooth(profile, config["smoothing_keV"] / step)
    peaks = []
    for sign, polarity in ((1, "positive"), (-1, "negative")):
        indices = [i for i in maxima(sign * filtered, round(config["peak_separation_keV"] / step))
                   if sign * filtered[i] > 1e-12]
        indices.sort(key=lambda index: (-sign * filtered[index], index))
        for rank, index in enumerate(indices[:config["peaks_per_sign"]], 1):
            matches, count = match_energy(energy[index], candidates, config["match_tolerance_keV"], config["max_matches"])
            row = {"channel_index": int(index), "energy_keV": float(energy[index]), "sign": polarity,
                   "rank_within_sign": rank, "raw_signed_deviance_residual": float(profile[index]),
                   "smoothed_signed_deviance_residual": float(filtered[index]),
                   "edge_region": bool(index < 3 * config["smoothing_keV"] / step or index > len(energy) - 1 - 3 * config["smoothing_keV"] / step),
                   "n_matches_within_tolerance": count, "matches_truncated": count > len(matches),
                   "ambiguous_energy_association": count > 1,
                   "candidate_elements": sorted({m["element"] for m in matches if m["element"]}),
                   "matches": matches, "conditional_positive_bump": None}
            if sign == 1 and observed is not None and config["conditional_bump_fit"]:
                row["conditional_positive_bump"] = positive_bump(observed, fitted, energy, energy[index], config["bump_sigma_keV"])
            peaks.append(row)
    pairs = []
    for positive in [row for row in peaks if row["sign"] == "positive"]:
        for negative in [row for row in peaks if row["sign"] == "negative"]:
            lo, hi = sorted((positive["energy_keV"], negative["energy_keV"]))
            if hi - lo <= config["pair_window_keV"]:
                pairs.append({"positive_channel": positive["channel_index"], "negative_channel": negative["channel_index"],
                              "positive_energy_keV": positive["energy_keV"], "negative_energy_keV": negative["energy_keV"],
                              "separation_keV": hi - lo,
                              "sign_pattern": "positive_lower_energy" if positive["energy_keV"] < negative["energy_keV"] else "negative_lower_energy",
                              "strong_anchor_between_lobes": any(lo <= a["energy_keV"] <= hi for a in anchors),
                              "possible_peak_shape_or_position_mismatch": True, "cause_proved": False})
    return peaks, pairs, filtered


def diagnose_arrays(observed, fitted, energy, catalog, config, rows=None):
    observed, fitted, energy = np.asarray(observed, float), np.asarray(fitted, float), np.asarray(energy, float)
    if observed.ndim != 2 or fitted.shape != observed.shape or energy.ndim != 1 or observed.shape[1] != len(energy) or len(energy) < 3 or not len(observed):
        raise ValueError("Expected nonempty matched (n,bins) arrays and a one-dimensional energy grid")
    if not np.isfinite(observed).all() or not np.isfinite(fitted).all() or np.any(observed < 0) or np.any(fitted < 0):
        raise ValueError("Observed/fitted counts must be finite and nonnegative")
    if not np.isfinite(energy).all() or np.any(np.diff(energy) <= 0) or not np.allclose(np.diff(energy), energy[1] - energy[0], rtol=1e-6, atol=1e-10):
        raise ValueError("Diagnostics require an increasing uniform energy grid")
    residual = signed_residual(observed, fitted)
    output = {"spectra": [], "cohort_median": {}}
    for index in range(len(observed)):
        anchors = strong_anchors(observed[index], fitted[index], energy, config)
        peaks, pairs, _ = profile_peaks(residual[index], energy, catalog + sum_positions(anchors), anchors, config,
                                         observed=observed[index], fitted=fitted[index])
        output["spectra"].append({"row_index": index, "row_metadata": rows[index] if rows else {},
                                   "strong_spectral_anchors": anchors, "peaks": peaks, "opposite_sign_lobe_pairs": pairs})
    median = np.median(residual, axis=0)
    anchors = strong_anchors(np.median(observed, axis=0), np.median(fitted, axis=0), energy, config)
    peaks, pairs, filtered = profile_peaks(median, energy, catalog + sum_positions(anchors), anchors, config)
    output["cohort_median"] = {"n_spectra": len(observed), "strong_spectral_anchors": anchors,
                                "peaks": peaks, "opposite_sign_lobe_pairs": pairs}
    profiles = {"energy_keV": energy, "signed_deviance_residual": residual,
                "smoothed_signed_deviance_residual": smooth(residual, config["smoothing_keV"] / (energy[1] - energy[0])),
                "cohort_median_signed_residual": median, "cohort_median_smoothed_signed_residual": filtered,
                "cohort_mean_signed_residual": np.mean(residual, axis=0)}
    return output, profiles


def _csv(path, records):
    fields = list(dict.fromkeys(key for row in records for key in row))
    with Path(path).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def _inputs(args):
    if args.input:
        root = args.input.resolve()
        if not (root / "summary.json").is_file() and (root / "results/summary.json").is_file():
            root = root / "results"
        summary_path = root / "summary.json"
        summary = json.loads(summary_path.read_text())
        if not str(summary.get("status", "")).startswith("completed"):
            raise ValueError("Input real-data run is incomplete")
        return [(name, root / name / "fit_arrays.npz", count) for name, count in DATASETS], summary_path
    datasets = []
    for value in args.dataset:
        name, path = value.split("=", 1)
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Dataset names must be simple unique directory names")
        datasets.append((name, Path(path).resolve(), None))
    if len({name for name, _, _ in datasets}) != len(datasets):
        raise ValueError("Repeated dataset names")
    return datasets, None


def run(args):
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostic outputs: {out}")
    config = {key: getattr(args, key) for key in DEFAULTS}
    if any(not np.isfinite(config[key]) or config[key] < 0 for key in
           ("smoothing_keV", "peak_separation_keV", "match_tolerance_keV", "anchor_merge_keV", "pair_window_keV")):
        raise ValueError("Diagnostic energy widths/tolerances must be finite and nonnegative")
    if any(config[key] < 1 for key in ("peaks_per_sign", "max_matches", "strong_peak_top_n")):
        raise ValueError("Peak/match counts must be positive")
    if config["bump_sigma_keV"] is not None and (not np.isfinite(config["bump_sigma_keV"]) or config["bump_sigma_keV"] <= 0):
        raise ValueError("A supplied diagnostic bump sigma must be finite and positive")
    if config["conditional_bump_fit"] and (config["bump_sigma_keV"] is None or not np.isfinite(config["bump_sigma_keV"]) or config["bump_sigma_keV"] <= 0):
        raise ValueError("--conditional-bump-fit requires an explicit positive --bump-sigma-keV (an arbitrary diagnostic choice)")
    table = args.line_table.resolve()
    provenance = args.line_provenance.resolve() if args.line_provenance else table.with_suffix(".provenance.json")
    catalog, line_source = load_lines(table, provenance)
    inputs, summary_path = _inputs(args)
    started = time.perf_counter()
    manifest = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
                "command_argv": sys.argv, "parameters": config, "interpretation": INTERPRETATION,
                "max_sum_positions_per_profile": config["strong_peak_top_n"] * (config["strong_peak_top_n"] + 1) // 2,
                "line_source": line_source, "script_sha256": sha256(__file__),
                "source_summary": {"path": str(summary_path), "sha256": sha256(summary_path)} if summary_path else None,
                "datasets": {}}
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(table, out / "line_table_snapshot.csv")
    shutil.copyfile(provenance, out / "line_table_provenance.json")
    write_json(out / "provenance.json", manifest)
    all_peaks, all_matches, all_pairs = [], [], []
    try:
        for name, path, expected_n in inputs:
            digest = sha256(path)
            with np.load(path, allow_pickle=False) as stored:
                observed, fitted, energy = [np.asarray(stored[key], float) for key in ("observed", "fitted", "energy_keV")]
                saved_deviance = np.asarray(stored["deviance"], float) if "deviance" in stored else None
            metadata_path, rows_path = path.parent / "metadata.json", path.parent / "rows.json"
            metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else None
            if expected_n is not None and len(observed) != expected_n:
                raise ValueError(f"{name}: incomplete cohort; expected {expected_n}, found {len(observed)}")
            if metadata and metadata.get("n") != len(observed):
                raise ValueError(f"{name}: array count differs from saved cohort metadata")
            rows = json.loads(rows_path.read_text()) if rows_path.is_file() else None
            if rows is not None and len(rows) != len(observed):
                raise ValueError("Saved row metadata count differs from fit arrays")
            result, profiles = diagnose_arrays(observed, fitted, energy, catalog, config, rows)
            directory = out / name
            directory.mkdir(exist_ok=False)
            np.savez_compressed(directory / "residual_profiles.npz", **profiles)
            write_json(directory / "diagnostics.json", result)
            if metadata_path.is_file():
                shutil.copyfile(metadata_path, directory / "source_metadata.json")
            for scope, record in [("per_spectrum", row) for row in result["spectra"]] + [("cohort_median", result["cohort_median"])]:
                base = {"dataset": name, "scope": scope, "row_index": record.get("row_index", -1),
                        "sample": record.get("row_metadata", {}).get("sample", "")}
                for index, peak in enumerate(record["peaks"]):
                    identity = f"{name}:{scope}:{base['row_index']}:{index}"
                    all_peaks.append({**base, "peak_id": identity, **{key: value for key, value in peak.items() if key != "matches"}})
                    for match in peak["matches"]:
                        all_matches.append({**base, "peak_id": identity, "residual_energy_keV": peak["energy_keV"], **match})
                all_pairs.extend({**base, **pair} for pair in record["opposite_sign_lobe_pairs"])
            difference = (float(np.max(np.abs(np.square(profiles["signed_deviance_residual"]).sum(axis=1) - saved_deviance)))
                          if saved_deviance is not None and saved_deviance.shape == (len(observed),) else None)
            manifest["datasets"][name] = {"fit_arrays": str(path), "fit_arrays_sha256": digest,
                "metadata": {"path": str(metadata_path), "sha256": sha256(metadata_path)} if metadata else None,
                "rows": {"path": str(rows_path), "sha256": sha256(rows_path)} if rows else None,
                "n_spectra": len(observed), "n_bins": len(energy), "all_supplied_rows_used": True,
                "complete_cohort_declared_by_source": expected_n is not None or metadata is not None,
                "n_per_spectrum_residual_peaks": sum(len(row["peaks"]) for row in result["spectra"]),
                "n_cohort_median_residual_peaks": len(result["cohort_median"]["peaks"]),
                "max_abs_recomputed_deviance_difference": difference,
                "residual_profiles_sha256": sha256(directory / "residual_profiles.npz")}
            if sha256(path) != digest:
                raise RuntimeError("Input fit arrays changed during diagnostics")
            write_json(out / "provenance.json", manifest)
        _csv(out / "residual_peaks.csv", all_peaks)
        _csv(out / "energy_matches.csv", all_matches)
        _csv(out / "opposite_sign_lobe_pairs.csv", all_pairs)
        if sha256(table) != line_source["line_table_sha256"] or sha256(__file__) != manifest["script_sha256"]:
            raise RuntimeError("Diagnostic code/reference changed during execution")
        manifest["status"] = "completed_diagnostics_only"
    except BaseException as error:
        manifest.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        manifest["wall_seconds"] = time.perf_counter() - started
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(out / "provenance.json", manifest)
    print(json.dumps({"output": str(out), "datasets": len(inputs), "residual_peaks": len(all_peaks),
                      "energy_matches": len(all_matches), "opposite_sign_pairs": len(all_pairs),
                      "model_changed": False, "diagnostic_hypotheses_only": True}), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Complete evaluate_real result root or enclosing run root")
    source.add_argument("--dataset", action="append", metavar="NAME=FIT_ARRAYS_NPZ", help="Explicit saved fit arrays; repeat to compare datasets")
    parser.add_argument("--line-table", type=Path, default=ROOT / "reference/line_energies_xraylib.csv")
    parser.add_argument("--line-provenance", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    for name, default in DEFAULTS.items():
        if name == "conditional_bump_fit":
            parser.add_argument("--conditional-bump-fit", action="store_true", default=default)
        else:
            parser.add_argument("--" + name.replace("_", "-"), type=int if isinstance(default, int) else float, default=default)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
