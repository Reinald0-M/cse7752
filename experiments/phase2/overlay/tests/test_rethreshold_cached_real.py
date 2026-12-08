"""Small threshold-only interface checks; no calibration or real fits are run."""
from pathlib import Path
import importlib.util
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("threshold_only_under_test", ROOT / "tools/rethreshold_cached_real.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


class ThresholdOnlyTests(unittest.TestCase):
    def arrays(self):
        return {"coef": np.array([[5., 1.], [0., 10.]]), "stderr": np.array([[1., np.inf], [np.inf, 2.]]),
                "raw_z": np.array([[5., 0.], [0., 5.]]), "present": np.zeros((2, 2), bool),
                "fitted": np.ones((2, 3)), "deviance": np.array([1., 2.]), "dof": np.array([3., 3.])}

    def test_only_presence_changes_and_old_presence_survives(self):
        arrays = self.arrays()
        before = {key: tool.array_identity(value) for key, value in arrays.items()}
        result = tool.threshold_arrays(arrays, np.array([4., 6.]))
        self.assertEqual(result["present"].tolist(), [[True, False], [False, False]])
        np.testing.assert_array_equal(result["present_uncalibrated"], arrays["present"])
        for name in arrays:
            self.assertEqual(tool.array_identity(arrays[name]), before[name])
            if name != "present":
                self.assertEqual(tool.array_identity(result[name]), before[name])

    def test_tampered_score_is_rejected(self):
        arrays = self.arrays()
        arrays["raw_z"][0, 0] += 1e-10
        with self.assertRaisesRegex(ValueError, "exactly recompute"):
            tool.threshold_arrays(arrays, np.array([4., 6.]))

    def test_subset_thresholds_follow_real_element_order(self):
        profile = {"thresholds": {"A": 1., "B": 2., "C": 3.}}
        np.testing.assert_array_equal(tool.threshold_vector(profile, ["C", "A"]), [3., 1.])
        with self.assertRaises(ValueError):
            tool.threshold_vector(profile, ["D"])

    def test_repeated_application_is_rejected(self):
        result = tool.threshold_arrays(self.arrays(), np.array([4., 6.]))
        with self.assertRaisesRegex(ValueError, "original uncalibrated"):
            tool.threshold_arrays(result, np.array([4., 6.]))


if __name__ == "__main__":
    unittest.main()
