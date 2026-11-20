import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pybaselines import Baseline
from sklearn.linear_model import Ridge


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "synthetic/synthetic_mixtures.csv"
STANDARDS_DIR = ROOT / "data" / "txrf-bruker-standards"
OUTPUT_DIR = ROOT / "outputs" / "signal-decomp"


def load_stds(file_path):
    data = pd.read_csv(file_path)
    data = data.rename(columns={data.columns[0]: "element"})
    return data


def energy_columns(data):
    columns = []
    for column in data.columns:
        try: # parse energy from column name
            energy = float(str(column).replace(" keV", ""))
            columns.append((column, energy))
        except ValueError:
            pass
    return sorted(columns, key=lambda item: item[1])


def load_samples(sample_fp, std_df):
    sample_fp = Path(sample_fp)
    files = [sample_fp]
    if not files:
        raise FileNotFoundError(f"No CSV sample files found in {sample_fp}")

    standard_columns = energy_columns(std_df)
    standard_energy = np.array([energy for _, energy in standard_columns])
    records = []
    for file_path in files:
        data = pd.read_csv(file_path)
        # extract energy columns from sample data
        sample_columns = energy_columns(data) 
        if len(sample_columns) < 2:
            continue
        sample_energy = np.array([energy for _, energy in sample_columns])
        counts = data[[column for column, _ in sample_columns]].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
        if "sample" in data:
            names = data["sample"].astype(str).tolist()
        elif "sample_id" in data:
            names = data["sample_id"].astype(str).tolist()
        else:
            names = [f"{file_path.stem}_{i}" for i in range(len(data))]
        for row, name in zip(counts, names):
            # interpolate the sample spectra to si grid
            interpolated = np.interp(standard_energy, sample_energy, row, left=0, right=0) 
            record = {"sample": f"{file_path.stem}_{name}"}
            record.update({str(column): value
                           for (column, _), value in zip(standard_columns, interpolated)})
            records.append(record)

    if not records:
        raise ValueError(f"No spectra with energy columns found in {sample_fp}")
    return pd.DataFrame(records)


def process_samples(sample_df):
    columns = [column for column in sample_df.columns if column != "sample"]
    values = sample_df[columns].to_numpy(float)
    baseline_fitter = Baseline()
    corrected = np.empty_like(values)
    for i, signal in enumerate(values):
        # fit baseline with asls and subtract it from the signal
        baseline, _ = baseline_fitter.asls(signal, lam=1e6, p=0.01, max_iter=10)
        corrected[i] = np.clip(signal - baseline, 0, None)
    values = corrected
    totals = values.sum(axis=1, keepdims=True)
    # max bin normalize
    values = values / np.maximum(totals, 1e-12)
    processed = sample_df.copy()
    processed[columns] = values
    return processed


def regression_fit(sample_df, std_df, alpha):
    # TODO: implement some sort of physics loss here
    # Differentiable optimization is most directly applicable
    # PEDS would make for a strong hybrid approach and a more dynamic choice
    columns = [column for column, _ in energy_columns(std_df)
               if column in sample_df.columns]
    elements = std_df["element"].astype(str).to_numpy()
    standards = std_df[columns].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
    standards = np.clip(standards, 0, None)
    # normalize standards
    standards /= np.maximum(standards.sum(axis=1, keepdims=True), 1e-12)
    samples = sample_df[columns].to_numpy(float)
    # fit ridge regression with non-negative coefficients
    model = Ridge(alpha=alpha, fit_intercept=False, positive=True)
    model.fit(standards.T, samples.T)
    coefficients = model.coef_
    # reconstruct the samples from the fitted coefficients and standards
    reconstructed = coefficients @ standards
    rmse = np.sqrt(np.mean((samples - reconstructed) ** 2, axis=1))
    return columns, elements, samples, coefficients, reconstructed, rmse


def decompose_signal(sample_df, std_df, alpha, output_dir):
    sample_df = process_samples(sample_df)
    # perform regression
    columns, elements, samples, coefficients, reconstructed, rmse = regression_fit(sample_df, std_df, alpha)
    energies = np.array([float(str(column).replace(" keV", "")) for column in columns])
    standards = std_df[columns].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
    standards = np.clip(standards, 0, None)
    standards /= np.maximum(standards.sum(axis=1, keepdims=True), 1e-12)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i, sample_name in enumerate(sample_df["sample"].astype(str)):
        weights = coefficients[i]
        fractions = weights / max(weights.sum(), 1e-12)
        included = weights >= weights.max() * 0.1 if weights.max() > 0 else np.zeros_like(weights, dtype=bool)
        results.append({
            "sample": sample_name,
            "rmse": rmse[i],
            "present_elements": ";".join(elements[included]),
            **{f"fraction_{element}": fractions[j] for j, element in enumerate(elements)},
        })

        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(energies, samples[i], color="black", label="Sample")
        axes[0].plot(energies, reconstructed[i], color="red", label="Reconstruction")
        for j in np.flatnonzero(included):
            axes[0].plot(energies, weights[j] * standards[j],
                alpha=0.6, lw=0.8, label=f"{elements[j]} contribution")
        axes[0].set_title(f"{sample_name} — RMSE {rmse[i]:.5g}")
        axes[0].set_ylabel("Normalized counts")
        axes[0].legend(fontsize=7, ncol=3)
        axes[0].grid(alpha=0.2)
        axes[1].plot(energies, samples[i] - reconstructed[i], color="blue", lw=0.8)
        axes[1].axhline(0, color="black", lw=0.6)
        axes[1].set_xlabel("Energy (keV)")
        axes[1].set_ylabel("Residual")
        axes[1].grid(alpha=0.2)
        fig.tight_layout()
        safe_name = "_".join(sample_name.replace("/", "_").replace("\\", "_").split())[:100]
        fig.savefig(plot_dir / f"{i:04d}_{safe_name}.png", dpi=140)
        plt.close(fig)

    pd.DataFrame(results).to_csv(output_dir / "decomposition.csv", index=False)
    print(f"Saved results to {output_dir / 'decomposition.csv'}")
    print(f"Saved plots to {plot_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-fp", type=Path, default=SAMPLE_DIR,)
    parser.add_argument("--standards-fp", type=Path,default=STANDARDS_DIR / "txrf_std_data.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--alpha", type=float, default=1e-6)
    args = parser.parse_args()

    std_df = load_stds(args.standards_fp)
    sample_df = load_samples(args.sample_fp, std_df)
    decompose_signal(sample_df, std_df, args.alpha, args.output_dir)


if __name__ == "__main__":
    main()
