"""Build a measured, series-level reference dictionary without altering inputs.

Each raw K/L/M measurement becomes a separate nonnegative photon-shape atom.
Negative reference ordinates are censored only in the new reference product;
observations are never processed here. Reference area is defined on the complete
native measurement grid, before fitting-window selection or detector response.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "data/txrf-bruker-standards/raw"
DEFAULT_CSV = ROOT / "data/txrf-bruker-standards/txrf_std_dict_v2.csv"
DEFAULT_PROVENANCE = DEFAULT_CSV.with_name("dict_v2_provenance.json")
BASELINE_COMMIT = "eb407052d00bbc8ca026a202933d7d8e7fbbb5d6"
BAD_SERIES = ("Rh_L", "Ru_L")
DEFAULT_TARGETS = (
    ROOT / "data/txrf-bruker-standards/txrf_std_data.csv",
    ROOT / "data/txrf-real-world/nist-1640a-restr.csv",
    ROOT / "data/txrf-real-world/nist-1643f-restr.csv",
    ROOT / "data/txrf-real-world/train_raw.csv",
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _display_path(path):
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


@lru_cache(maxsize=1)
def _forward():
    name = "_cse7752_dictionary_forward"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("forward_model.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _validate_grid(energy):
    e = np.asarray(energy, float)
    if e.ndim != 1 or len(e) < 2 or not np.isfinite(e).all() or np.any(np.diff(e) <= 0):
        raise ValueError("reference energies must be finite, increasing bin centres")
    if not np.allclose(np.diff(e), np.diff(e)[0], rtol=1e-7, atol=1e-10):
        raise ValueError("reference energy grid must be uniform")
    return e


def _grid_metadata(energy):
    e = _validate_grid(energy)
    width = float(e[1] - e[0])
    return {"n_bins": len(e), "first_center_keV": float(e[0]),
            "last_center_keV": float(e[-1]), "step_keV": width,
            "first_edge_keV": float(e[0] - width / 2),
            "last_edge_keV": float(e[-1] + width / 2),
            "sha256_float64_le": hashlib.sha256(np.asarray(e, dtype="<f8").tobytes()).hexdigest()}


def energy_from_csv(path):
    values = []
    for col in pd.read_csv(path, nrows=0).columns:
        try:
            values.append(float(str(col).replace(" keV", "")))
        except ValueError:
            continue
    return _validate_grid(np.asarray(sorted(values), float))


def _line_evidence(element):
    """Return energies from installed xraylib, never inferred relative rates."""
    try:
        import xraylib
        z = xraylib.SymbolToAtomicNumber(element)
        line = xraylib.LA1_LINE if element in {"Rh", "Ru"} else xraylib.KA1_LINE
        return {"package": "xraylib", "version": xraylib.__version__,
                "function": "LineEnergy", "line": "La1" if element in {"Rh", "Ru"} else "Ka1",
                "energy_keV": float(xraylib.LineEnergy(z, line))}
    except (ImportError, ValueError) as error:
        return {"status": "unavailable", "reason": str(error), "energy_keV": None}


def _source_revision():
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                         stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"],
                                        stderr=subprocess.DEVNULL, text=True).strip()
        return {"commit": commit, "dirty": bool(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _write_new_files(products):
    paths = [Path(path).resolve() for path, _ in products]
    if len(set(paths)) != len(paths):
        raise ValueError("output products require distinct paths")
    for path in paths:
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    created = []
    try:
        for path, (_, content) in zip(paths, products):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                created.append(path)
                stream.write(content)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def build_dictionary(raw_dir=DEFAULT_RAW, output_csv=DEFAULT_CSV,
                     provenance_json=DEFAULT_PROVENANCE, *, target_grid_csvs=None,
                     excluded_series=BAD_SERIES, min_observable_area=0.05):
    """Write a full-native-grid dictionary and auditable physical exclusions.

    Target grids produce visibility diagnostics only. The solver must apply the
    area rule separately for each observed grid, without globally deleting an
    element whose other series remains observable.
    """
    raw_dir, output_csv, provenance_json = map(Path, (raw_dir, output_csv, provenance_json))
    for path in (output_csv, provenance_json):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    if not np.isfinite(min_observable_area) or not 0 <= min_observable_area <= 1:
        raise ValueError("min_observable_area must be between zero and one")
    reference_path = raw_dir / "Si_K.txt"
    if not reference_path.exists():
        raise FileNotFoundError("Si_K.txt is required to define the canonical native grid")
    reference = np.loadtxt(reference_path, skiprows=1)
    if reference.ndim != 2 or reference.shape[1] != 2:
        raise ValueError("raw standards require energy and ordinate columns")
    canonical = _validate_grid(reference[:, 0])
    excluded_series = tuple(str(x) for x in excluded_series)
    unsupported = set(excluded_series) - set(BAD_SERIES)
    if unsupported:
        raise ValueError(f"no physical exclusion reason supplied for {sorted(unsupported)}")
    source_records, row_records, shapes = [], [], {}
    for path in sorted(raw_dir.glob("*.txt")):
        match = re.fullmatch(r"([A-Z][a-z]?)_([KLM])", path.stem)
        if match is None:
            raise ValueError(f"unrecognised element/series filename {path.name}")
        element, series = match.groups()
        data = np.loadtxt(path, skiprows=1)
        if data.ndim != 2 or data.shape[1] != 2 or not np.isfinite(data).all():
            raise ValueError(f"invalid raw standard {path}")
        energy = _validate_grid(data[:, 0])
        measured = data[:, 1]
        positive = np.maximum(measured, 0)
        area = float(positive.sum())
        if area <= 0:
            raise ValueError(f"standard has no positive area: {path}")
        unit = positive / area
        aligned = _forward().resample(unit, energy, canonical)
        retained = float(aligned.sum())
        if retained > 1 + 1e-10:
            raise ValueError(f"rebinning unexpectedly created area for {path}")
        shape = dict(atom=path.stem, element=element, series=series,
                     source_file=_display_path(path), source_sha256=_sha(path),
                     source_total_nonnegative=area,
                     negative_bins_clipped=int(np.count_nonzero(measured < 0)))
        source_records.append({**shape, "raw_signed_total": float(measured.sum()),
                               "negative_ordinate_area_removed": float(-measured[measured < 0].sum()),
                               "native_grid": _grid_metadata(energy),
                               "strongest_bin_energy_keV": float(energy[np.argmax(positive)]),
                               "canonical_retained_fraction": retained,
                               "canonical_lost_fraction": max(0.0, 1 - retained),
                               "excluded": path.stem in excluded_series})
        shapes[path.stem] = aligned
        if path.stem not in excluded_series:
            row_records.append((shape, aligned))
    if not row_records:
        raise ValueError("no dictionary atoms remain")
    energy_cols = [f"{energy:.4f}" for energy in canonical]
    if len(set(energy_cols)) != len(energy_cols):
        raise ValueError("four-decimal energy labels would lose native-grid information")
    frame = pd.DataFrame([{**meta, **dict(zip(energy_cols, values))} for meta, values in row_records])
    csv_bytes = frame.to_csv(index=False, float_format="%.17g").encode()
    bad = []
    window = (canonical >= 1.5) & (canonical <= 14.5)
    for atom in excluded_series:
        if atom not in shapes:
            continue
        record = next(r for r in source_records if r["atom"] == atom)
        cosine = None
        if "Cl_K" in shapes:
            left, right = shapes[atom][window], shapes["Cl_K"][window]
            denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
            cosine = float(left @ right / denominator) if denominator > 0 else None
        bad.append({"atom": atom, "element": record["element"],
                    "reason": "measured series is dominated by a Cl-K-like feature; reliable series identity is unavailable",
                    "task_evidence": "cse7752_agent_brief/materials/FINDINGS.md, D4a",
                    "strongest_measured_bin_keV": record["strongest_bin_energy_keV"],
                    "cl_K_cosine_1p5_to_14p5_keV": cosine,
                    "expected_line_energy_source": _line_evidence(record["element"]),
                    "interpretation": "unusable reference; not evidence that this element is absent from a sample"})
    targets = []
    for path in (DEFAULT_TARGETS if target_grid_csvs is None else target_grid_csvs):
        path = Path(path)
        energy = energy_from_csv(path)
        source_shapes = np.stack([values for _, values in row_records])
        fractions = _forward().resample(source_shapes, canonical, energy).sum(axis=1)
        rows = [{"atom": meta["atom"], "element": meta["element"],
                 "retained_fraction": float(fraction),
                 "excluded_for_grid": bool(fraction < min_observable_area or fraction <= 1e-12),
                 "reason": "below minimum visible fraction" if fraction < min_observable_area else (
                     "zero visible area" if fraction <= 1e-12 else None)}
                for (meta, _), fraction in zip(row_records, fractions)]
        targets.append({"reference_csv": _display_path(path), "reference_csv_sha256": _sha(path),
                        "energy_grid": _grid_metadata(energy), "atoms": rows,
                        "n_visible_atoms": sum(not row["excluded_for_grid"] for row in rows),
                        "visible_elements": sorted({row["element"] for row in rows if not row["excluded_for_grid"]})})
    provenance = {"schema_version": 1, "implementation": "reconstructed Phase 2 measured-series dictionary",
                  "baseline_commit": BASELINE_COMMIT, "source_revision": _source_revision(),
                  "builder_source_sha256": _sha(__file__),
                  "forward_source_sha256": _sha(Path(__file__).with_name("forward_model.py")),
                  "raw_directory": _display_path(raw_dir), "canonical_grid_source": _display_path(reference_path),
                  "canonical_grid": _grid_metadata(canonical),
                  "normalization": "per-photon mass on full native measurement grid before target crop and detector response",
                  "negative_reference_policy": "negative reference ordinates become zero in this new shape product; all raw files remain unchanged; observations are not clipped",
                  "resampling": "cumulative counts at bin edges; per-file native coordinates, including Ag_L phase, are retained",
                  "series_ratio_prior": None, "invented_line_strengths": False,
                  "n_source_files": len(source_records), "n_atoms": len(row_records),
                  "n_elements": int(frame.element.nunique()), "sources": source_records,
                  "physical_exclusions": bad, "min_observable_area": float(min_observable_area),
                  "target_visibility": targets,
                  "output_csv": _display_path(output_csv), "output_csv_sha256": hashlib.sha256(csv_bytes).hexdigest()}
    json_bytes = (json.dumps(provenance, indent=2, allow_nan=False) + "\n").encode()
    _write_new_files([(output_csv, csv_bytes), (provenance_json, json_bytes)])
    return {"output_csv": str(output_csv.resolve()), "provenance_json": str(provenance_json.resolve()),
            "output_csv_sha256": provenance["output_csv_sha256"],
            "provenance_sha256": hashlib.sha256(json_bytes).hexdigest(),
            "n_atoms": len(frame), "n_elements": int(frame.element.nunique())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE)
    parser.add_argument("--target-grid", type=Path, action="append", default=None,
                        help="CSV energy columns used for visibility diagnostics, not global cropping")
    parser.add_argument("--min-observable-area", type=float, default=0.05)
    args = parser.parse_args()
    result = build_dictionary(args.raw_dir, args.output_csv, args.provenance,
                              target_grid_csvs=args.target_grid,
                              min_observable_area=args.min_observable_area)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
