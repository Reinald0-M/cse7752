"""Infrastructure tests use isolated toy Git repositories, never project inputs."""
from pathlib import Path
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


preserve = load("preservation_tool", ROOT / "tools/preserve_checkpoint.py")
runner = load("recorded_runner", ROOT / "tools/run_recorded.py")


class PreservationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        for name, contents in {"src/signal-decomp.py": "# baseline fixture\n", "data/original.txt": "immutable\n",
                               ".gitignore": "outputs/\n"}.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD").strip()
        harness = self.repo / "eval/acceptance_eval.py"
        harness.parent.mkdir()
        harness.write_bytes((ROOT / "eval/acceptance_eval.py").read_bytes())
        (self.repo / "src/new_solver.py").write_text("def answer(): return 42\n")
        self.git("add", ".")
        self.git("commit", "-qm", "reconstruction")

    def tearDown(self):
        self.temp.cleanup()

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.repo), *args], stderr=subprocess.PIPE).decode()

    def test_checkpoint_really_restores_commit_and_ignored_run(self):
        run = self.repo / "outputs/run01"
        run.mkdir(parents=True)
        (run / "raw.json").write_text('{"value": 2}\n')
        result = preserve.create_checkpoint(self.repo, self.root / "snapshot", base=self.base,
                                            include_runs=("outputs/run01",))
        restored = Path(result["restored_repository"])
        self.assertTrue(result["new_commit_absent_before_bundle_fetch"])
        self.assertEqual((restored / "outputs/run01/raw.json").read_bytes(), (run / "raw.json").read_bytes())
        self.assertEqual((restored / "src/new_solver.py").read_bytes(), (self.repo / "src/new_solver.py").read_bytes())
        with self.assertRaises(ValueError):
            preserve.create_checkpoint(self.repo, self.root / "snapshot", base=self.base)

    def test_protected_mutation_is_rejected(self):
        (self.repo / "data/original.txt").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "Protected"):
            preserve.create_checkpoint(self.repo, self.root / "bad", base=self.base)
        self.assertFalse((self.root / "bad").exists())

    def test_both_phase_commits_survive(self):
        phase1 = self.git("rev-parse", "HEAD").strip()
        self.git("tag", "phase1-rebuilt")
        (self.repo / "src/new_solver.py").write_text("def answer(): return 43\n")
        self.git("add", "src/new_solver.py")
        self.git("commit", "-qm", "phase 2 candidate")
        phase2 = self.git("rev-parse", "HEAD").strip()
        result = preserve.create_checkpoint(self.repo, self.root / "two_phases", base=self.base)
        restored = result["restored_repository"]
        for commit in [phase1, phase2]:
            subprocess.check_call(["git", "-C", restored, "cat-file", "-e", commit + "^{commit}"])
        old = subprocess.check_output(["git", "-C", restored, "show", "phase1-rebuilt:src/new_solver.py"])
        self.assertEqual(old, b"def answer(): return 42\n")
        self.assertEqual((Path(restored) / "src/new_solver.py").read_text(), "def answer(): return 43\n")

    def test_uncommitted_new_source_is_not_silently_omitted(self):
        (self.repo / "src/forgotten.py").write_text("# important new code\n")
        with self.assertRaisesRegex(ValueError, "untracked"):
            preserve.create_checkpoint(self.repo, self.root / "missing_source", base=self.base)
        self.assertFalse((self.root / "missing_source").exists())

    def test_tampered_member_is_detected(self):
        result = preserve.create_checkpoint(self.repo, self.root / "good", base=self.base)
        bad = self.root / "tampered.zip"
        with zipfile.ZipFile(result["archive"]) as source, zipfile.ZipFile(bad, "w") as dest:
            for info in source.infolist():
                contents = source.read(info.filename)
                if info.filename == "overlay/src/new_solver.py":
                    contents += b"# corruption\n"
                dest.writestr(info, contents)
        with self.assertRaisesRegex(ValueError, "checksum"):
            preserve.verify_archive(bad)

    def test_runner_records_failure_without_shell_interpretation(self):
        run = self.root / "recorded"
        literal = "$(touch MUST_NOT_EXIST)"
        metadata = runner.run_recorded([sys.executable, "-c", "import sys; print(sys.argv[1]); sys.exit(7)", literal],
                                       run, cwd=self.root, seed=123)
        self.assertEqual(metadata["exit_code"], 7)
        self.assertEqual((run / "stdout.txt").read_text().strip(), literal)
        self.assertFalse((self.root / "MUST_NOT_EXIST").exists())
        self.assertEqual(metadata["declared_seed"], 123)
        saved = json.loads((run / "run_manifest.json").read_text())
        self.assertEqual(saved["stdout_sha256"], hashlib.sha256((run / "stdout.txt").read_bytes()).hexdigest())
        self.assertGreaterEqual(saved["wall_seconds"], 0)
        with self.assertRaises(FileExistsError):
            runner.run_recorded([sys.executable, "-V"], run)


if __name__ == "__main__":
    unittest.main()
