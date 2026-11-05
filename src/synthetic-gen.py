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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standards-dir", type=Path, default=DEFAULT_STANDARDS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=67)
    args = parser.parse_args()
    print(f"Saved {args.n} synthetic spectra to {generate(args.n, args.seed, args.standards_dir, args.output_dir)}")


if __name__ == "__main__":
    main()
