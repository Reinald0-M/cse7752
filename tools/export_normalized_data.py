#!/usr/bin/env python3
"""Export shared-scale display data from immutable cached P1 visualization cases.

This module only performs arithmetic on saved arrays. It does not import the
solver, fit parameters, change presence calls, or modify any input file.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


REAL_IDS = ("real_nist1640a_row0000", "real_nist1643f_row0000", "real_txrf_train_row0000")
SYNTHETIC_ID = "synthetic_clean_validation_row0000"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def csv_file(path: Path, header, rows) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def same_array(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def load_source(root: Path, case_id: str):
    p = root / f"{case_id}.npz"
    j = p.with_suffix(".json")
    fingerprints = {str(x.resolve()): sha(x) for x in (p, j)}
    with np.load(p, allow_pickle=False) as saved:
        arrays = {k: saved[k].copy() for k in saved.files}
    meta = json.loads(j.read_text())
    if int(meta["row"]) != 0:
        raise ValueError("Only the original fixed row 0 is supported")
    return arrays, meta, fingerprints


def validate_source_unchanged(fingerprints: dict) -> None:
    for name, expected in fingerprints.items():
        if sha(Path(name)) != expected:
            raise ValueError(f"Input changed during display export: {name}")


def save_npz(path: Path, arrays: dict, original: dict) -> None:
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        for key, value in original.items():
            if not same_array(saved[key], value):
                raise ValueError(f"Raw cached field changed in export: {key}")


def export_real(source: Path, destination: Path, case_id: str):
    original, old_meta, fingerprints = load_source(source, case_id)
    a = {k: v.copy() for k, v in original.items()}
    y = a["observed"]
    fitted = a["fitted"]
    components = a["components"]
    background = a["background_derived"]
    if y.ndim != 1 or fitted.shape != y.shape or components.shape[1] != len(y):
        raise ValueError("Unexpected real case shapes")
    scale = float(np.max(y))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Positive observed peak required for display normalization")
    residual = y - fitted
    normalized_residual = residual / scale
    rmse_raw = float(np.sqrt(np.mean(np.square(residual))))
    rmse_norm = float(np.sqrt(np.mean(np.square(normalized_residual))))
    rmse_reference = math.sqrt(math.fsum(float(v) ** 2 for v in residual) / len(y)) / scale
    if not np.isclose(rmse_norm, rmse_reference, rtol=1e-13, atol=1e-16):
        raise ValueError("RMSE failed independent scalar arithmetic check")
    if not np.isclose(rmse_norm, rmse_raw / scale, rtol=1e-13, atol=1e-16):
        raise ValueError("RMSE scale relationship failed")

    total = float(np.sum(fitted))
    if not total > 0:
        raise ValueError("Positive reconstructed total required for component shares")
    component_counts = components.sum(axis=1)
    shares = component_counts / total * 100.0
    background_share = float(background.sum() / total * 100.0)
    top = [int(i) for i in old_meta["top_component_indices"]]
    valid = np.flatnonzero(a["present"] & (a["coef"] > 0))
    expected_top = valid[np.argsort(-a["coef"][valid], kind="stable")][:5].tolist()
    if top != expected_top:
        raise ValueError("Top component selection differs from fixed original rule")
    other = np.setdiff1d(np.arange(len(a["elements"])), top)
    other_share = float(shares[other].sum())
    display_sum = float(shares[top].sum() + other_share + background_share)
    if not np.isclose(display_sum, 100.0, rtol=0, atol=1e-10):
        raise ValueError("Reconstructed-count shares do not add to 100%")

    a.update(normalized_observed=y / scale,
             normalized_fitted=fitted / scale,
             normalized_components=components / scale,
             normalized_background_derived=background / scale,
             normalization_scale=np.asarray(scale),
             residual_normalized=normalized_residual,
             rmse_norm=np.asarray(rmse_norm), rmse_raw=np.asarray(rmse_raw),
             elemental_share_reconstructed_counts_percent=shares,
             background_share_reconstructed_counts_percent=np.asarray(background_share),
             other_share_reconstructed_counts_percent=np.asarray(other_share),
             displayed_top_indices=np.asarray(top, dtype=np.int64),
             displayed_top_share_percent=shares[top])
    closure = float(np.max(np.abs(a["normalized_components"].sum(0)
                                   + a["normalized_background_derived"]
                                   - a["normalized_fitted"])))
    if closure > 1e-12:
        raise ValueError("Normalized additive decomposition failed to close")
    sign_matches = bool(np.array_equal(np.sign(residual), np.sign(normalized_residual)))
    if not sign_matches:
        raise ValueError("Residual sign changed")
    if not np.array_equal(a["present"], a["raw_z"] > a["thresholds"]):
        raise ValueError("Existing frozen threshold dispatch is inconsistent")

    meta = copy.deepcopy(old_meta)
    meta.update(display_revision="Shared observed-peak normalization with elemental decomposition focus",
                new_model_fit_performed=False, threshold_tuning_performed=False,
                display_only=True,
                display_source={"path": str(source.resolve()), "files_sha256": fingerprints},
                normalization={"type": "observed_peak_shared", "scale": scale,
                    "definition": "s=max(observed); all observed/reconstructed/element/background curves divided by the same s",
                    "clipped_to_unit_interval": False, "independent_curve_normalization": False},
                display_metrics={"n_bins": len(y), "normalization_scale": scale,
                    "rmse_norm": rmse_norm, "rmse_raw": rmse_raw,
                    "rmse_scope": "Scalar across ALL channels of this fixed observed spectrum",
                    "residual_definition": "(observed - reconstructed_mean) / max(observed)"},
                component_share={"denominator": "sum of reconstructed mean counts, including background",
                    "denominator_counts": total, "unit": "percent of reconstructed counts",
                    "top_component_elements": [str(a["elements"][i]) for i in top],
                    "top_component_share_percent": shares[top].tolist(),
                    "other_share_percent": other_share, "background_share_percent": background_share,
                    "displayed_sum_percent": display_sum,
                    "interpretation": "Spectral count allocation, not chemical mass/molar fractions or concentration"})
    npz_path = destination / f"{case_id}.npz"
    save_npz(npz_path, a, original)
    write_json(npz_path.with_suffix(".json"), meta)
    curve_fields = ["energy_keV", "observed_normalized", "reconstructed_normalized",
                    "background_derived_normalized", "residual_normalized"]
    curve_fields += [f"component_{el}_normalized" for el in a["elements"]]
    csv_file(destination / f"{case_id}_normalized_curves.csv", curve_fields,
             zip(a["energy_keV"], a["normalized_observed"], a["normalized_fitted"],
                 a["normalized_background_derived"], a["residual_normalized"], *a["normalized_components"]))
    csv_file(destination / f"{case_id}_component_shares.csv",
             ["component", "retained_count_integral", "share_reconstructed_counts_percent", "display_group"],
             [(str(el), float(count), float(share), "named_top" if i in top else "other")
              for i, (el, count, share) in enumerate(zip(a["elements"], component_counts, shares))]
             + [("Background (derived)", float(background.sum()), background_share, "background")])
    display_rows = [(str(a["elements"][i]), float(shares[i])) for i in top]
    display_rows += [("Other fitted elements", other_share), ("Background (derived)", background_share)]
    csv_file(destination / f"{case_id}_display_shares.csv", ["component", "percent_of_reconstructed_counts"], display_rows)
    validate_source_unchanged(fingerprints)
    check = {"case_id": case_id, "source_files_unchanged": True,
             "raw_cached_arrays_preserved_byte_for_byte": True,
             "single_common_observed_peak_scale": scale,
             "normalized_observed_peak": float(a["normalized_observed"].max()),
             "normalized_fitted_peak": float(a["normalized_fitted"].max()),
             "model_or_component_independent_rescaling": False,
             "unit_interval_clipping": False,
             "normalized_additive_closure_max_abs_error": closure,
             "residual_sign_matches_observed_minus_fitted": sign_matches,
             "rmse_norm": rmse_norm, "rmse_raw": rmse_raw,
             "independent_scalar_RMSE_norm": rmse_reference,
             "RMSE_raw_divided_by_scale": rmse_raw / scale,
             "all_channels_used": len(y), "top_selection_unchanged": True,
             "threshold_dispatch_unchanged": True,
             "shares_including_background_sum_percent": float(shares.sum() + background_share),
             "top_other_background_sum_percent": display_sum,
             "new_model_fit_performed": False}
    return check


def export_synthetic(source: Path, destination: Path):
    original, old_meta, fingerprints = load_source(source, SYNTHETIC_ID)
    if "fitted" in original or "background_derived" in original:
        raise ValueError("Expected coefficient-only case with no cached reconstructed mean/background")
    a = {k: v.copy() for k, v in original.items()}
    truth = a["truth_coef_retained"]
    scale = float(truth.sum())
    if not scale > 0:
        raise ValueError("Positive synthetic true-element total is required")
    a.update(coefficient_normalization_scale=np.asarray(scale),
             truth_coef_normalized=truth / scale,
             coef_normalized=a["coef"] / scale)
    meta = copy.deepcopy(old_meta)
    meta.update(display_only=True, new_model_fit_performed=False,
                display_revision="Shared true-element count-total normalization for coefficient-only comparison",
                display_source={"path": str(source.resolve()), "files_sha256": fingerprints},
                coefficient_normalization={"scale": scale,
                    "definition": "Divide BOTH saved true and fitted retained-window coefficients by sum of saved true elemental counts",
                    "unit": "retained counts / total true elemental retained counts",
                    "independently_normalized_fit": False,
                    "true_total_normalized": float(a["truth_coef_normalized"].sum()),
                    "fitted_total_normalized": float(a["coef_normalized"].sum()),
                    "interpretation": "A common display denominator, not certified chemical fractions; estimated total is deliberately not forced to 1"},
                spectrum_RMSE_available=False,
                spectrum_RMSE_reason="The source cache did not save a reconstructed mean; no spectrum or background or RMSE is invented")
    p = destination / f"{SYNTHETIC_ID}.npz"
    save_npz(p, a, original)
    write_json(p.with_suffix(".json"), meta)
    csv_file(destination / f"{SYNTHETIC_ID}_normalized_coefficients.csv",
             ["element", "truth_retained_counts", "fitted_retained_counts", "truth_normalized", "fit_normalized", "detected"],
             [(str(el), float(t), float(c), float(tn), float(cn), bool(present))
              for el, t, c, tn, cn, present in zip(a["elements"], truth, a["coef"],
                  a["truth_coef_normalized"], a["coef_normalized"], a["present"])])
    validate_source_unchanged(fingerprints)
    return {"case_id": SYNTHETIC_ID, "source_files_unchanged": True,
            "raw_cached_arrays_preserved_byte_for_byte": True,
            "coefficient_normalization_scale": scale,
            "same_true_count_denominator_used_for_true_and_estimated": True,
            "normalized_true_total": float(a["truth_coef_normalized"].sum()),
            "normalized_fitted_total": float(a["coef_normalized"].sum()),
            "fitted_total_not_forced_to_one": True,
            "reconstructed_mean_or_background_fabricated": False,
            "spectrum_RMSE_fabricated": False,
            "source_optimizer_converged": bool(old_meta["converged"]),
            "new_model_fit_performed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Existing preliminary data directory")
    parser.add_argument("--out", type=Path, required=True, help="New normalized presentation root")
    args = parser.parse_args()
    source = args.source.resolve()
    root = args.out.resolve()
    destination = root / "data"
    checks = root / "checks"
    destination.mkdir(parents=True, exist_ok=True)
    checks.mkdir(parents=True, exist_ok=True)
    expected_outputs = [destination / f"{name}.npz" for name in (*REAL_IDS, SYNTHETIC_ID)]
    if any(p.exists() for p in expected_outputs):
        raise FileExistsError("Refusing to overwrite existing normalized case exports")
    real_checks = [export_real(source, destination, case_id) for case_id in REAL_IDS]
    synthetic_check = export_synthetic(source, destination)
    csv_file(destination / "reconstruction_RMSE_summary.csv",
             ["case_id", "n_bins", "observed_peak_scale", "RMSE_raw_counts", "RMSE_normalized_intensity"],
             [(c["case_id"], c["all_channels_used"], c["single_common_observed_peak_scale"], c["rmse_raw"], c["rmse_norm"])
              for c in real_checks])
    report = {"all_checks_passed": True,
              "scope": "Display-only arithmetic from immutable cached P1 cases; no optimization, model, threshold or source-data changes",
              "normalization_policy": "One positive max(observed) scale per real spectrum, shared by every curve; no independent scaling or clipping",
              "RMSE_policy": "One scalar normalized-intensity RMSE over all saved channels; lower panel residual is not labelled an RMSE curve",
              "share_policy": "Elemental, Other and derived-background shares sum to reconstructed counts, not concentration",
              "real_cases": real_checks, "synthetic_case": synthetic_check,
              "script_sha256": sha(Path(__file__).resolve()),
              "numpy_version": np.__version__}
    write_json(checks / "normalization_validation.json", report)
    print(json.dumps({"out": str(root), "all_checks_passed": True,
                      "real_metrics": [{k: c[k] for k in ["case_id", "single_common_observed_peak_scale", "rmse_norm", "rmse_raw"]}
                                       for c in real_checks],
                      "synthetic_coefficient_scale": synthetic_check["coefficient_normalization_scale"]}, indent=2))


if __name__ == "__main__":
    main()
