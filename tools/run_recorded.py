#!/usr/bin/env python3
"""Run an argv command in a new directory while retaining reproducibility evidence."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_state(cwd: Path) -> dict | None:
    def git(*args):
        return subprocess.check_output(["git", "-C", str(cwd), *args], stderr=subprocess.DEVNULL).decode()
    try:
        return {"root": git("rev-parse", "--show-toplevel").strip(),
                "commit": git("rev-parse", "HEAD").strip(),
                "status_porcelain": git("status", "--porcelain", "--untracked-files=normal"),
                "tracked_diff_sha256": hashlib.sha256(git("diff", "HEAD", "--binary").encode()).hexdigest()}
    except subprocess.CalledProcessError:
        return None


def _versions() -> dict:
    versions = {}
    for name in ["numpy", "scipy", "pandas", "scikit-learn", "jax", "jaxlib", "optax", "pybaselines", "pytest"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run_recorded(command: list[str], out: Path, *, cwd: Path | None = None,
                 seed: int | None = None, config: Path | None = None,
                 inputs: tuple[Path, ...] = ()) -> dict:
    if not command:
        raise ValueError("An argv command is required")
    cwd = (cwd or Path.cwd()).resolve()
    out = out.absolute()
    out.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    metadata = {"schema_version": 1, "status": "running", "command_argv": command,
                "cwd": str(cwd), "declared_seed": seed,
                "seed_note": "Metadata only; the command must itself accept/use this seed.",
                "started_utc": started, "python": sys.version, "python_executable": sys.executable,
                "platform": platform.platform(), "package_versions": _versions(),
                "environment_note": "Versions describe the recorder; invoke this tool with the experiment interpreter when that environment is required.",
                "thread_environment": {key: os.environ.get(key) for key in
                                       ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "JAX_PLATFORMS", "JAX_ENABLE_X64"]},
                "git": _git_state(cwd), "inputs": []}
    for path in inputs:
        path = path.resolve()
        if not path.is_file():
            raise ValueError(f"Input is not a file: {path}")
        metadata["inputs"].append({"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha(path)})
    if config is not None:
        config = config.resolve()
        snapshot = out / ("config_snapshot" + config.suffix)
        data = config.read_bytes()
        snapshot.write_bytes(data)
        metadata["config"] = {"source": str(config), "snapshot": snapshot.name,
                              "sha256": hashlib.sha256(data).hexdigest()}
    manifest = out / "run_manifest.json"
    def save():
        temporary = out / "run_manifest.json.tmp"
        temporary.write_text(json.dumps(metadata, indent=2) + "\n")
        temporary.replace(manifest)
    save()
    start = time.perf_counter()
    with (out / "stdout.txt").open("wb") as stdout, (out / "stderr.txt").open("wb") as stderr:
        try:
            process = subprocess.Popen(command, cwd=cwd, stdout=stdout, stderr=stderr, start_new_session=True)
        except OSError as error:
            metadata.update({"status": "launch_failed", "exit_code": 127, "launch_error": str(error)})
        else:
            interrupted = False
            while True:
                try:
                    _, status, usage = os.wait4(process.pid, 0)
                    break
                except KeyboardInterrupt:
                    interrupted = True
                    try:
                        os.killpg(process.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
            process.returncode = os.waitstatus_to_exitcode(status)
            metadata.update({"status": "completed", "exit_code": process.returncode,
                             "interrupted": interrupted,
                             "resource_usage": {"user_seconds": usage.ru_utime, "system_seconds": usage.ru_stime,
                                                "peak_rss_kib_wait4": usage.ru_maxrss / (1024 if sys.platform == "darwin" else 1),
                                                "peak_rss_scope": "wait4 maximum individual process RSS; not a simultaneous process-tree sum",
                                                "minor_faults": usage.ru_minflt, "major_faults": usage.ru_majflt}})
    metadata["wall_seconds"] = time.perf_counter() - start
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["stdout_sha256"] = _sha(out / "stdout.txt")
    metadata["stderr_sha256"] = _sha(out / "stderr.txt")
    save()
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    parser.add_argument("--seed", type=int)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--input", action="append", type=Path, default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Provide the command after --")
    metadata = run_recorded(command, args.out, cwd=args.cwd, seed=args.seed,
                            config=args.config, inputs=tuple(args.input))
    print(json.dumps({"manifest": str(args.out.absolute() / "run_manifest.json"),
                      "exit_code": metadata["exit_code"], "wall_seconds": metadata["wall_seconds"]}, indent=2))
    code = metadata["exit_code"]
    return code if 0 <= code <= 255 else min(255, 128 - code) if code < 0 else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        print(f"Recorded run failed: {error}", file=sys.stderr)
        sys.exit(1)
