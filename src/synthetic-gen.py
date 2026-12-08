"""
makes synthetic (t)xrf spectra by a linear combination of measured elemental standards
linear spectral mixing model; realistic xrf background needs instrument and matrix physics (too hard)

relevant literature
 - https://doi.org/10.1088/0508-3443/12/9/314 (poissonian noise)
 - https://doi.org/10.1107/S1600577519000651 (background modeling)
 - https://d-nb.info/1224352157/34 (linear mixing model)
"""

from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys
from functools import lru_cache

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STANDARDS = ROOT / "data" / "txrf-bruker-standards" / "raw"
DEFAULT_OUTPUT = ROOT / "data" / "synthetic"


def read_standards(directory: Path):
    si_path = directory / "Si_K.txt" 
    if not si_path.exists():
        raise FileNotFoundError(f"Si ref not here: {si_path}")
    si_values = np.loadtxt(si_path, skiprows=1)
    energy = si_values[:, 0] # silicon makes up quartz disks used for TXRF, so use its energy grid for all spectra since always present
    spectra = {}
    totals = []
    for path in sorted(directory.glob("*.txt")):
        values = np.loadtxt(path, skiprows=1)
        counts = np.clip(np.interp(energy, values[:, 0], values[:, 1], left=0, right=0), 0, None) # interp to si
        totals.append(float(counts.sum()))
        element = path.stem.split("_", 1)[0] # get ele name
        spectra[element] = spectra.get(element, np.zeros_like(counts)) + counts # save as ele name
    return energy, spectra, np.asarray(totals)


def make_baseline(length: int, peak: float, rng: np.random.Generator) -> np.ndarray:
    # baseline important due to txrf high snr; can adjust for xrf; typically quadratic in nature
    x = np.linspace(-1, 1, length)
    curve = rng.uniform(-0.5, 1.0)
    shape = 1 + rng.uniform(-0.5, 0.5) * x + curve * x**2
    shape -= shape.min()
    shape /= max(shape.max(), 1e-12)
    return shape * peak * rng.uniform(0, 0.05) # 5% baseline noise but can be adjusted


def generate(n: int, seed: int, standards_dir: Path, output_dir: Path) -> Path:
    # TODO: maybe add a way to specify the elements? or specific fractions of elements? 
    
    energy, reference_spectra, reference_totals = read_standards(standards_dir)
    elements = sorted(reference_spectra)
    si_index = elements.index("Si")
    templates = np.stack([reference_spectra[e] for e in elements])
    areas = templates.sum(axis=1)
    templates = templates / areas[:, None] # normalize refs 
    
    # varying snr via poisson noise by varying total counts
    rng = np.random.default_rng(seed)
    low_total = max(1, int(reference_totals[reference_totals > 0].min()))
    high_total = max(low_total, int(reference_totals.max())) 

    rows = []
    for sample_id in range(n):
        # sample number of elements
        n_elements = int(rng.integers(2, min(8, len(elements)) + 1))
        other_indices = np.delete(np.arange(len(elements)), si_index)
        selected = np.concatenate(([si_index], rng.choice(other_indices, size=n_elements - 1, replace=False)))
        fractions = rng.dirichlet(np.ones(n_elements)) 
        # pure elemental combination
        clean = fractions @ templates[selected]
        total = int(np.exp(rng.uniform(np.log(low_total), np.log(high_total))))
        expected = clean * total # scale to total counts
        expected += make_baseline(len(energy), float(expected.max()), rng) # add baseline noise
        observed = rng.poisson(expected)
        # generate csv
        row = {"sample_id": sample_id,
               "mixture": ";".join(f"{elements[i]}:{w:.4f}" for i, w in zip(selected, fractions)),
               "target_total_counts": total}
        row.update({f"{e:.4f} keV": int(v) for e, v in zip(energy, observed)})
        rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "synthetic_mixtures.csv"
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


# The legacy generate() above deliberately retains its original behavior and RNG
# sequence.  The opt-in path below has its own reproducible contract.
PERTURB_RANGES = {
    "offset_keV": (-0.025, 0.025),
    "gain": (-0.003, 0.003),
    "sigma64_keV": (0.0, 0.035),
    "fano_a_fraction": (0.5, 0.5),
    "escape_frac": (0.0, 0.02),
    "tail_frac": (0.0, 0.03),
    "background_fraction": (0.005, 0.05),
    "background_width_keV": (1.5, 4.0),
}


@lru_cache(maxsize=1)
def _forward_model():
    """Load the sibling even when imported by absolute path via importlib."""
    if "forward_model" in sys.modules:
        return sys.modules["forward_model"]
    path = Path(__file__).with_name("forward_model.py")
    spec = importlib.util.spec_from_file_location("forward_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load forward model at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["forward_model"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop("forward_model", None)
        raise
    return module


def _uniform_energy(energy):
    E = np.asarray(energy, dtype=float)
    if E.ndim != 1 or len(E) < 2 or not np.isfinite(E).all():
        raise ValueError("energy_keV must be a finite one-dimensional grid")
    step = np.diff(E)
    if step[0] <= 0 or not np.allclose(step, step[0], rtol=1e-7, atol=1e-10):
        raise ValueError("energy_keV must be strictly increasing and uniform")
    return E


def _normalise_ranges(ranges):
    supplied = {} if ranges is None else dict(ranges)
    unknown = set(supplied) - set(PERTURB_RANGES)
    if unknown:
        raise ValueError(f"Unknown perturbation ranges: {sorted(unknown)}")
    result = {}
    for key, default in PERTURB_RANGES.items():
        value = supplied.get(key, default)
        bounds = (float(value), float(value)) if np.ndim(value) == 0 else tuple(value)
        if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
            raise ValueError(f"{key} requires finite ordered (low, high) bounds")
        result[key] = (float(bounds[0]), float(bounds[1]))
    if result["gain"][0] <= -1:
        raise ValueError("gain must remain greater than -1")
    for key in ("sigma64_keV", "background_fraction"):
        if result[key][0] < 0:
            raise ValueError(f"{key} cannot be negative")
    if result["background_width_keV"][0] <= 0:
        raise ValueError("background_width_keV must be positive")
    for key in ("fano_a_fraction", "escape_frac", "tail_frac"):
        lo, hi = result[key]
        if lo < 0 or hi > 1:
            raise ValueError(f"{key} must be within [0, 1]")
    return result


def _native_templates(standards_dir, energy_keV):
    """Full-area-normalised element templates; crop losses are not normalised out."""
    directory = Path(standards_dir)
    master = np.loadtxt(directory / "Si_K.txt", skiprows=1)[:, 0]
    E = _uniform_energy(master if energy_keV is None else energy_keV)
    fm = _forward_model()
    spectra, full_area = {}, {}
    for path in sorted(directory.glob("*.txt")):
        values = np.loadtxt(path, skiprows=1)
        source_E = _uniform_energy(values[:, 0])
        counts = np.maximum(values[:, 1], 0.0)
        element = path.stem.split("_", 1)[0]
        rebinned = fm.resample(counts, source_E, E)
        spectra[element] = spectra.get(element, np.zeros_like(E)) + rebinned
        full_area[element] = full_area.get(element, 0.0) + float(counts.sum())
    names = sorted(e for e in spectra if full_area[e] > 0)
    if not names:
        raise ValueError("No positive-area standards were found")
    return E, names, np.stack([spectra[e] / full_area[e] for e in names])


def _background_shape(E, rng, width_range, family):
    """Smooth positive family implemented independently of the referee's continuum."""
    x = np.linspace(-1.0, 1.0, len(E))
    if family == "polynomial":
        c = rng.uniform(-0.5, 0.5, size=3)
        shape = (1.0 + c[0] * x + c[1] * x**2 + c[2] * x**3) ** 2 + 0.05
        parameters = {"family": family, "coefficients": c.tolist(), "floor": 0.05}
    elif family == "smooth":
        shape = np.full_like(E, 0.02)
        bumps = []
        for _ in range(3):
            width = float(rng.uniform(*width_range))
            center = float(rng.uniform(E[0], E[-1]))
            amplitude = float(rng.gamma(1.5))
            shape += amplitude * np.exp(-0.5 * ((E - center) / width) ** 4)
            bumps.append({"width_keV": width, "center_keV": center, "amplitude": amplitude})
        parameters = {"family": family, "bumps": bumps, "floor": 0.02}
    else:
        raise ValueError("background_shape must be 'smooth' or 'polynomial'")
    parameters["normalising_maximum"] = float(shape.max())
    return shape / shape.max(), parameters


def make_perturbed(n, seed, *, energy_keV=None, standards_dir=DEFAULT_STANDARDS,
                   templates=None, elements=None, ranges=None, control="mixture",
                   blank_fraction=0.2, si_absent_fraction=0.5, poisson=True,
                   total_range=(1e4, 5e7), background_shape="smooth", tau_keV=0.06):
    """Generate independent development spectra and explicit count-level truth.

    ``templates`` may be supplied as (n_elements, n_bins) photon templates on
    ``energy_keV``. Rows are per-photon templates (area at most one); their areas
    are preserved, not renormalised. With no supplied templates,
    raw native standards are full-area normalised before conservative rebinning.

    ``control='null'`` draws blank / Si-absent / Si-present cases with default
    probabilities 0.2 / 0.5 / 0.3. ``present`` denotes the physical composition
    before response, while ``coef_retained`` is the expected element net count
    remaining in the observed window. The two must not be conflated at edges.
    ``ranges`` accepts either (low, high) pairs or fixed scalar values.
    """
    if isinstance(n, bool) or int(n) != n or n < 0:
        raise ValueError("n must be a nonnegative integer")
    n = int(n)
    if control not in {"mixture", "null", "blank", "si_absent", "si_present"}:
        raise ValueError("Unknown control type")
    if (not np.isfinite([blank_fraction, si_absent_fraction]).all()
            or blank_fraction < 0 or si_absent_fraction < 0
            or blank_fraction + si_absent_fraction > 1):
        raise ValueError("Null control probabilities must be nonnegative and sum to <=1")
    if len(total_range) != 2 or not np.isfinite(total_range).all():
        raise ValueError("total_range requires two finite bounds")
    if total_range[0] <= 0 or total_range[1] < total_range[0]:
        raise ValueError("total_range requires 0 < low <= high")
    if not np.isfinite(tau_keV) or tau_keV <= 0:
        raise ValueError("tau_keV must be positive")
    limits = _normalise_ranges(ranges)
    if templates is None:
        if elements is not None:
            raise ValueError("elements is only used with explicit templates")
        E, names, T = _native_templates(standards_dir, energy_keV)
        template_source = "raw native standards, full-area normalised before conservative rebin"
    else:
        if energy_keV is None or elements is None:
            raise ValueError("Explicit templates require energy_keV and elements")
        E = _uniform_energy(energy_keV)
        T = np.asarray(templates, dtype=float)
        names = [str(e) for e in elements]
        if T.shape != (len(names), len(E)) or len(names) == 0 or len(set(names)) != len(names):
            raise ValueError("Template shape or unique element names are invalid")
        if not np.isfinite(T).all() or (T < 0).any() or not (T.sum(1) > 0).any():
            raise ValueError("Templates must be finite, nonnegative, with some positive area")
        if (T.sum(1) > 1 + 1e-8).any():
            raise ValueError("Explicit per-photon template areas cannot exceed one")
        template_source = "explicit templates; supplied areas retained without renormalisation"
    if control in {"null", "si_present"} and "Si" not in names:
        raise ValueError("Si-present/null controls require Si in elements")
    if background_shape not in {"smooth", "polynomial"}:
        raise ValueError("Unknown background_shape")
    rng = np.random.default_rng(seed)
    fm = _forward_model()
    si = names.index("Si") if "Si" in names else None
    others = np.array([i for i in range(len(names)) if i != si], dtype=int)
    if len(others) == 0 and (control == "si_absent"
                            or (control == "null" and si_absent_fraction > 0)):
        raise ValueError("Si-absent mixtures require at least one other element")
    Y = np.zeros((n, len(E)), dtype=np.int64 if poisson else float)
    expected = np.zeros((n, len(E)), dtype=float)
    background = np.zeros_like(expected)
    pre = np.zeros((n, len(names)), dtype=float)
    retained = np.zeros_like(pre)
    totals = np.zeros(n)
    nuisance, kinds, background_parameters = [], [], []
    # A clean fixed-response calibration reuses the response once rather than
    # processing every absent template for every spectrum.
    fixed_response = all(limits[k][0] == limits[k][1] for k in (
        "offset_keV", "gain", "sigma64_keV", "fano_a_fraction", "escape_frac", "tail_frac"))
    transformed_fixed = None
    for i in range(n):
        kind = control
        if control == "null":
            u = rng.random()
            kind = "blank" if u < blank_fraction else (
                "si_absent" if u < blank_fraction + si_absent_fraction else "si_present")
        elif control == "mixture":
            kind = "si_present" if si is not None else "si_absent"
        total = float(np.exp(rng.uniform(np.log(total_range[0]), np.log(total_range[1]))))
        totals[i] = total
        if kind == "blank":
            selected = np.empty(0, dtype=int)
        elif kind == "si_present":
            k = int(rng.integers(2 if len(others) else 1, min(8, len(names)) + 1))
            selected = np.r_[si, rng.choice(others, size=k - 1, replace=False)]
        else:
            if len(others) == 0:
                raise ValueError("Si-absent mixtures require at least one other element")
            k = int(rng.integers(min(2, len(others)), min(8, len(others)) + 1))
            selected = rng.choice(others, size=k, replace=False)
        if len(selected):
            pre[i, selected] = total * rng.dirichlet(np.ones(len(selected)))
        p = {key: float(rng.uniform(*bounds)) for key, bounds in limits.items()}
        variance = p["sigma64_keV"] ** 2
        params = dict(offset_keV=p["offset_keV"], gain=p["gain"],
                      a=p["fano_a_fraction"] * variance,
                      b=(1.0 - p["fano_a_fraction"]) * variance / 6.4,
                      escape_frac=p["escape_frac"], tail_frac=p["tail_frac"], tau_keV=float(tau_keV))
        if len(selected):
            if fixed_response:
                if transformed_fixed is None:
                    transformed_fixed = fm.apply_response(T, E, **params)
                response_templates = transformed_fixed[selected]
            else:
                response_templates = fm.apply_response(T[selected], E, **params)
            retained[i, selected] = pre[i, selected] * response_templates.sum(axis=1)
            signal = pre[i, selected] @ response_templates
        else:
            signal = np.zeros_like(E)
        positive_peaks = T.max(axis=1)
        positive_peaks = positive_peaks[positive_peaks > 0]
        reference_peak = (float(signal.max()) if len(selected)
                          else total * float(np.median(positive_peaks)))
        shape, shape_parameters = _background_shape(E, rng, limits["background_width_keV"], background_shape)
        background[i] = shape * reference_peak * p["background_fraction"]
        shape_parameters["scale_counts_per_bin"] = reference_peak * p["background_fraction"]
        background_parameters.append(shape_parameters)
        expected[i] = signal + background[i]
        Y[i] = rng.poisson(expected[i]) if poisson else expected[i]
        nuisance.append({**params, "sigma64_keV": p["sigma64_keV"],
                         "background_fraction": p["background_fraction"]})
        kinds.append(kind)
    return {
        "counts": Y, "expected": expected, "background": background,
        "energy_keV": E, "elements": names, "coef_pre_response": pre,
        "coef_retained": retained, "present": pre > 0, "nuisance": nuisance,
        "control_kind": kinds, "target_total_counts": totals, "seed": int(seed),
        "background_parameters": background_parameters,
        "generation_spec": {
            "schema_version": 1, "control": control, "blank_fraction": float(blank_fraction),
            "si_absent_fraction": float(si_absent_fraction), "poisson": bool(poisson),
            "ranges": {k: list(v) for k, v in limits.items()}, "total_range": list(total_range),
            "background_shape": background_shape, "tau_keV": float(tau_keV),
            "response_order": ["broaden", "low_energy_tail", "si_escape", "recalibrate"],
            "template_source": template_source, "template_area": T.sum(1).tolist(),
            "template_sha256": hashlib.sha256(np.asarray(T, dtype="<f8").tobytes()).hexdigest(),
            "energy_sha256": hashlib.sha256(np.asarray(E, dtype="<f8").tobytes()).hexdigest(),
            "truth_convention": "pre-response composition and observed-window retained net counts recorded separately",
        },
    }


def generate_perturbed(n, seed, standards_dir, output_dir, *, output_prefix="synthetic_perturbed",
                       **kwargs):
    """Write new opt-in products, refusing to overwrite any existing product."""
    if not output_prefix or Path(output_prefix).name != output_prefix:
        raise ValueError("output_prefix must be a nonempty filename stem")
    directory = Path(output_dir)
    paths = {"spectra": directory / f"{output_prefix}_spectra.csv",
             "truth": directory / f"{output_prefix}_truth.csv",
             "metadata": directory / f"{output_prefix}_metadata.json"}
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    out = make_perturbed(n, seed, standards_dir=standards_dir, **kwargs)
    spectra = pd.DataFrame(out["counts"], columns=[f"{e:.8f} keV" for e in out["energy_keV"]])
    spectra.insert(0, "sample_id", np.arange(n))
    truth = pd.DataFrame({"sample_id": np.arange(n), "seed": seed,
                          "control_kind": out["control_kind"], "target_total_counts": out["target_total_counts"],
                          "background_counts": out["background"].sum(1),
                          "background_parameters": [json.dumps(p, sort_keys=True) for p in out["background_parameters"]]})
    coefficient_columns = {}
    for j, e in enumerate(out["elements"]):
        coefficient_columns[f"coef_pre_{e}"] = out["coef_pre_response"][:, j]
        coefficient_columns[f"coef_retained_{e}"] = out["coef_retained"][:, j]
    truth = pd.concat([truth, pd.DataFrame(coefficient_columns), pd.DataFrame(out["nuisance"])], axis=1)
    metadata = {"n": int(n), "seed": int(seed), "elements": out["elements"],
                "energy_keV": out["energy_keV"].tolist(), **out["generation_spec"]}
    directory.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for name, frame in [("spectra", spectra), ("truth", truth)]:
            with paths[name].open("x") as stream:
                created.append(paths[name])
                frame.to_csv(stream, index=False)
        with paths["metadata"].open("x") as stream:
            created.append(paths["metadata"])
            json.dump(metadata, stream, indent=2)
            stream.write("\n")
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standards-dir", type=Path, default=DEFAULT_STANDARDS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--perturb", action="store_true", help="write new perturbed spectra and count-level truth")
    parser.add_argument("--control", choices=["mixture", "null", "blank", "si_absent", "si_present"], default="mixture")
    parser.add_argument("--blank-fraction", type=float, default=0.2)
    parser.add_argument("--si-absent-fraction", type=float, default=0.5)
    parser.add_argument("--output-prefix", default="synthetic_perturbed")
    parser.add_argument("--background-shape", choices=["smooth", "polynomial"], default="smooth")
    parser.add_argument("--total-counts-range", type=float, nargs=2, default=(1e4, 5e7), metavar=("LOW", "HIGH"))
    parser.add_argument("--tau-kev", type=float, default=0.06)
    for key, bounds in PERTURB_RANGES.items():
        parser.add_argument("--" + key.lower().replace("_", "-") + "-range", dest=key,
                            type=float, nargs=2, default=bounds, metavar=("LOW", "HIGH"))
    args = parser.parse_args()
    if args.perturb:
        paths = generate_perturbed(args.n, args.seed, args.standards_dir, args.output_dir,
            output_prefix=args.output_prefix, ranges={key: getattr(args, key) for key in PERTURB_RANGES},
            control=args.control, blank_fraction=args.blank_fraction, si_absent_fraction=args.si_absent_fraction,
            total_range=args.total_counts_range, background_shape=args.background_shape, tau_keV=args.tau_kev)
        for kind, path in paths.items():
            print(f"Saved {kind} to {path}")
    else:
        print(f"Saved {args.n} synthetic spectra to {generate(args.n, args.seed, args.standards_dir, args.output_dir)}")


if __name__ == "__main__":
    main()
