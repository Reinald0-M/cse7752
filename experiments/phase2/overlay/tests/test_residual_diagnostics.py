"""Independent small numerical checks; fixtures are not physical reference values."""
from pathlib import Path
import importlib.util
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("residual_diagnostics_under_test", ROOT / "src/residual_diagnostics.py")
diagnostics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostics)


class ResidualDiagnosticTests(unittest.TestCase):
    def test_signed_poisson_residual_has_correct_zero_count_limit(self):
        observed = np.array([0., 4., 9.])
        fitted = np.array([2., 4., 3.])
        residual = diagnostics.signed_residual(observed, fitted)
        self.assertEqual(residual[0], -2.)
        self.assertEqual(residual[1], 0.)
        self.assertAlmostEqual(residual[2] ** 2, 2 * (9 * np.log(3) - 6), places=12)

    def test_bump_recovers_known_artificial_counts_without_changing_mean(self):
        energy = np.linspace(0, 2, 201)
        fitted = np.full(len(energy), 5.)
        basis = np.exp(-.5 * ((energy - 1.) / .05) ** 2)
        basis /= basis.sum()
        observed = fitted + 250 * basis
        original = fitted.copy()
        result = diagnostics.positive_bump(observed, fitted, energy, 1., .05)
        self.assertAlmostEqual(result["amplitude_window_counts"], 250., places=5)
        self.assertAlmostEqual(result["conditional_deviance_drop"], diagnostics.poisson_deviance(observed, fitted), places=7)
        np.testing.assert_array_equal(fitted, original)

    def test_pair_flags_and_bounded_sum_candidates(self):
        energy = np.linspace(0, 2, 201)
        residual = np.zeros(len(energy))
        residual[95], residual[105] = 5., -4.
        config = {**diagnostics.DEFAULTS, "smoothing_keV": 0., "peaks_per_sign": 2}
        anchors = [{"energy_keV": 1., "origins": ["fitted"], "smoothed_counts": 10., "channel_index": 100}]
        peaks, pairs, _ = diagnostics.profile_peaks(residual, energy, [], anchors, config)
        self.assertEqual(len(peaks), 2)
        self.assertEqual(len(pairs), 1)
        self.assertTrue(pairs[0]["strong_anchor_between_lobes"])
        self.assertFalse(pairs[0]["cause_proved"])
        a = [{"energy_keV": float(x)} for x in [1, 2, 3]]
        self.assertEqual(len(diagnostics.sum_positions(a)), 3 * 4 // 2)

    def test_reference_copy_keeps_missing_values_and_uses_no_rates(self):
        lines, metadata = diagnostics.load_lines(ROOT / "reference/line_energies_xraylib.csv",
                                                 ROOT / "reference/line_energies_xraylib.provenance.json")
        self.assertEqual(metadata["table_rows"], 70)
        self.assertGreater(metadata["missing_energy_fields_not_filled"], 0)
        self.assertFalse(metadata["rates_used"])
        self.assertFalse(any(line["line"] == "Ka1/Kb1_rate" for line in lines))
        self.assertFalse(any(line["energy_keV"] <= 0 for line in lines))


if __name__ == "__main__":
    unittest.main()
