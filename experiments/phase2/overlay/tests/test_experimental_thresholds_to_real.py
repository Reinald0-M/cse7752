"""Small mocked interface checks; no spectra, calibration or fitting are run."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("experimental_real_under_test", ROOT / "tools/apply_experimental_thresholds_to_real.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


class ExperimentalThresholdTests(unittest.TestCase):
    def protocol(self):
        # These are toy counters and strings, not reference/experimental results.
        frozen = {"status": "frozen_unvalidated", "validation_scores_or_truth_read": False,
                  "elements": ["A", "B"], "thresholds": {"A": 2., "B": 4.},
                  "threshold_rule": "toy frozen rule", "score_floor": 2., "safety_factor": 2.,
                  "target_fpr": .1, "pipeline_config": {"max_iter": 10}, "sample_counts": {"calibration": 5, "validation": 10},
                  "seeds": {"calibration": 1, "validation": 2}, "validation_criterion": "empirical"}
        for field in ("config_sha256", "dictionary_sha256", "entry_sha256", "solver_sha256", "core_sha256",
                      "forward_sha256", "base_forward_sha256", "physical_model_sha256", "phase2_core_sha256",
                      "phase2_forward_sha256", "grid_sha256", "generation_dictionary_sha256", "generator_sha256", "input_config_sha256"):
            frozen[field] = "mock-hash"
        candidate = deepcopy(frozen)
        candidate.update(status="failed_empirical_candidate", empirical_target_passed=False,
                         validation_scores_or_truth_read=True, confidence95_passed=False,
                         is_validated_confidence_certificate=False, default_certificate_written=False,
                         frozen_spec_sha256="mock-frozen-file-hash")
        candidate["validation"] = {key: True for key in
                                   ("source_unchanged", "dictionary_unchanged", "all_scores_finite", "all_fit_values_valid")}
        candidate["validation"]["per_element"] = {
            "A": {"FP_validation": 0, "n_absent_validation": 10, "empirical_FPR_validation": 0., "empirical_passed": True, "passed": True},
            "B": {"FP_validation": 2, "n_absent_validation": 10, "empirical_FPR_validation": .2, "empirical_passed": False, "passed": False}}
        return frozen, candidate

    def arrays(self):
        return {"coef": np.array([[5., 1.], [0., 10.]]), "stderr": np.array([[1., np.inf], [np.inf, 2.]]),
                "raw_z": np.array([[5., 0.], [0., 5.]]), "present": np.array([[True, False], [False, True]]),
                "fitted": np.ones((2, 3)), "signed_deviance_residual": np.zeros((2, 3)),
                "deviance": np.array([1., 2.]), "dof": np.array([3., 3.]), "extra_nuisance_array": np.array([.1, .2])}

    def test_failed_result_is_retained_without_rounding(self):
        frozen, candidate = self.protocol()
        failed = tool.validate_failed_protocol(frozen, candidate, "mock-frozen-file-hash")
        self.assertEqual(failed, {"B": {"false_positives": 2, "n_absent": 10,
                                        "empirical_FPR": .2, "target_fpr": .1, "passed": False}})
        self.assertFalse(candidate["empirical_target_passed"])

    def test_passed_or_unfinished_candidate_is_rejected(self):
        frozen, candidate = self.protocol()
        for update in ({"empirical_target_passed": True}, {"status": "running"},
                       {"validation_scores_or_truth_read": False}, {"is_validated_confidence_certificate": True}):
            changed = {**candidate, **update}
            with self.assertRaises(ValueError):
                tool.validate_failed_protocol(frozen, changed, "mock-frozen-file-hash")

    def test_postfreeze_tuning_and_misreported_failure_are_rejected(self):
        frozen, candidate = self.protocol()
        changed = deepcopy(candidate)
        changed["thresholds"]["B"] = np.nextafter(changed["thresholds"]["B"], np.inf)
        with self.assertRaisesRegex(ValueError, "changed after"):
            tool.validate_failed_protocol(frozen, changed, "mock-frozen-file-hash")
        changed = deepcopy(candidate)
        changed["validation"]["per_element"]["B"]["empirical_FPR_validation"] = .1
        with self.assertRaisesRegex(ValueError, "differs from counts"):
            tool.validate_failed_protocol(frozen, changed, "mock-frozen-file-hash")

    def test_threshold_only_preserves_every_continuous_array(self):
        arrays = self.arrays()
        before = {name: tool.array_identity(value) for name, value in arrays.items()}
        result = tool.threshold_arrays(arrays, np.array([5., 4.]))
        self.assertEqual(result["present"].tolist(), [[False, False], [False, True]])
        self.assertEqual(tool.array_identity(result["present_uncalibrated"]), before["present"])
        for name in arrays:
            self.assertEqual(tool.array_identity(arrays[name]), before[name])
            if name != "present":
                self.assertEqual(tool.array_identity(result[name]), before[name])

    def test_tampered_raw_score_or_repeated_processing_is_rejected(self):
        arrays = self.arrays()
        arrays["raw_z"][0, 0] += 1e-10
        with self.assertRaisesRegex(ValueError, "exactly recompute"):
            tool.threshold_arrays(arrays, np.array([5., 4.]))
        result = tool.threshold_arrays(self.arrays(), np.array([5., 4.]))
        with self.assertRaisesRegex(ValueError, "original uncalibrated"):
            tool.threshold_arrays(result, np.array([5., 4.]))

    def test_element_subset_and_fixed_distinct_sample_order(self):
        np.testing.assert_array_equal(tool.threshold_vector({"thresholds": {"A": 2., "B": 4., "C": 3.}}, ["C", "A"]), [3., 2.])
        with self.assertRaises(ValueError):
            tool.threshold_vector({"thresholds": {"A": 2.}}, ["B"])
        rows = [{"sample": sample} for sample in ("x", "x", "x", "y", "y", "y", "z", "z", "z")]
        self.assertEqual(tool._representative_rows(rows), [0, 3, 6])

    def test_actual_stage_schema_uses_frozen_hash_not_absent_recipe_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            (repo / "src").mkdir()
            frozen, candidate = self.protocol()
            sources = {}
            for name, (field, relative) in tool.MODEL_FIELDS.items():
                path = repo / relative
                path.write_text("# mock physical component " + name)
                frozen[field] = candidate[field] = tool.sha256(path)
                sources[name] = {"sha256": tool.sha256(path)}
            for alias, field in (("phase2_core_sha256", "core_sha256"), ("phase2_forward_sha256", "forward_sha256")):
                frozen[alias] = candidate[alias] = frozen[field]
            physical = {field: frozen[field] for field, _ in tool.MODEL_FIELDS.values()}
            frozen["physical_model_sha256"] = candidate["physical_model_sha256"] = tool._json_hash(physical)
            entry = repo / "src/poisson_decomp.py"
            entry.write_text("# mock original entry")
            for record in (frozen, candidate):
                record["entry_sha256"] = record["solver_sha256"] = tool.sha256(entry)
            sources["solver"] = {"path": str(entry), "sha256": tool.sha256(entry)}
            frozen_path = repo / "frozen_thresholds_unvalidated.json"
            tool.write_json(frozen_path, frozen)
            candidate["frozen_spec_sha256"] = tool.sha256(frozen_path)
            start = {key: value for key, value in frozen.items() if key not in {"threshold_rule", "thresholds", "elements"}}
            start.update(status="validation_start", frozen_spec_sha256=tool.sha256(frozen_path))
            start_path = repo / "validation_start_spec.json"
            tool.write_json(start_path, start)
            candidate["validation_start_spec_sha256"] = tool.sha256(start_path)
            candidate_path = repo / "failed_empirical_candidate.json"
            tool.write_json(candidate_path, candidate)
            manifest = {**start, "status": "completed", "candidate_status": candidate["status"],
                        "candidate_file": candidate_path.name, "validation_start_spec_sha256": tool.sha256(start_path)}
            tool.write_json(repo / "run_manifest.json", manifest)
            _, _, failed, _ = tool._protocol_checks(repo, repo, frozen_path, candidate_path, {"sources": sources})
            self.assertEqual(set(failed), {"B"})
            (repo / "src/forward_model_phase2.py").write_text("# drifted physical component")
            with self.assertRaisesRegex(ValueError, "Changed physical component"):
                tool._protocol_checks(repo, repo, frozen_path, candidate_path, {"sources": sources})


if __name__ == "__main__":
    unittest.main()
