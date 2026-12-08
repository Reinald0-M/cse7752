#!/usr/bin/env python3
"""Preserve committed reconstruction changes and explicitly selected resources.

The incremental bundle requires the fixed upstream baseline.  Unchanged upstream
source/data are deliberately not duplicated.  No upload or remote mutation occurs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import zipfile

BASELINE = "eb407052d00bbc8ca026a202933d7d8e7fbbb5d6"
BASELINE_URL = "https://github.com/Reinald0-M/cse7752"
HARNESS_SHA256 = "0c799eef99eb297c804b0d94dd56a1468a4637eb93a7b9a2c74f15119b5e62b3"
DERIVED = {"__pycache__", ".pytest_cache", ".ruff_cache", ".git"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(repo: Path, *arguments: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *arguments], stderr=subprocess.PIPE)


def resolve_commit(repo: Path, ref: str) -> str:
    return git(repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()


def _relative_name(value: str) -> str:
    name = PurePosixPath(value)
    if not value or name.as_posix() == "." or name.is_absolute() or ".." in name.parts or "\\" in value:
        raise ValueError(f"Unsafe archive path: {value!r}")
    return name.as_posix()


def _derived(path: str) -> bool:
    return any(part in DERIVED for part in Path(path).parts) or path.endswith((".pyc", ".pyo"))


def protected_files(repo: Path, base: str, harness_sha: str = HARNESS_SHA256) -> dict:
    """Check every original data file, B0 and the independently supplied referee."""
    names = git(repo, "ls-tree", "-r", "--name-only", "-z", base).decode().split("\0")
    checked = []
    for name in names:
        if not (name.startswith("data/") or name == "src/signal-decomp.py"):
            continue
        path = repo / name
        expected = hashlib.sha256(git(repo, "show", f"{base}:{name}")).hexdigest()
        if path.is_symlink() or not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Protected baseline file differs: {name}")
        checked.append({"path": name, "sha256": expected})
    harness = repo / "eval/acceptance_eval.py"
    if harness.is_symlink() or not harness.is_file() or sha256(harness) != harness_sha:
        raise ValueError("Acceptance harness is missing or differs from the frozen referee")
    return {"baseline_files": checked, "harness_sha256": harness_sha}


def _copy_file(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Only regular files can be preserved: {source}")
    if destination.exists():
        raise ValueError(f"Duplicate resource destination: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if sha256(source) != sha256(destination):
        raise ValueError(f"Resource changed while being copied: {source}")


def _copy_resource(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.exists():
        raise ValueError(f"Resource is absent or a symlink: {source}")
    if source.is_file():
        _copy_file(source, destination)
        return
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if _derived(str(relative)):
            continue
        if path.is_symlink():
            raise ValueError(f"Resource contains a symlink: {path}")
        if path.is_file():
            _copy_file(path, destination / relative)


def verify_archive(archive: Path) -> dict:
    """Verify all bytes, names, sizes and membership without trusting extraction."""
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        names = [item.filename for item in infos]
        if len(names) != len(set(names)):
            raise ValueError("Archive has duplicate member names")
        for info in infos:
            _relative_name(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Archive contains a symlink")
        manifest = json.loads(zf.read("MANIFEST.json"))
        expected = {row["path"] for row in manifest["files"]} | {"MANIFEST.json"}
        if len(expected) != len(manifest["files"]) + 1 or set(names) != expected:
            raise ValueError("Manifest and archive membership differ")
        for row in manifest["files"]:
            name = _relative_name(row["path"])
            data = zf.read(name)
            if len(data) != row["size_bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Archive checksum mismatch: {name}")
    return {"archive_sha256": sha256(archive), "verified_members": len(manifest["files"]),
            "head_commit": manifest["head_commit"], "baseline_commit": manifest["baseline_commit"]}


def restore_check(archive: Path, source_repo: Path, destination: Path,
                  harness_sha: str = HARNESS_SHA256) -> dict:
    """Restore from a baseline-only fetch; do not borrow the new commit locally."""
    verification = verify_archive(archive)
    destination.mkdir(parents=True, exist_ok=False)
    package = destination / "package"
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(package)  # membership/path/symlink checks completed above
    manifest = json.loads((package / "MANIFEST.json").read_text())
    repo = destination / "repository"
    subprocess.check_call(["git", "init", "-q", str(repo)])
    git(repo, "fetch", "--depth=1", "--no-tags", str(source_repo), manifest["baseline_commit"])
    git(repo, "checkout", "--detach", manifest["baseline_commit"])
    missing = subprocess.run(["git", "-C", str(repo), "cat-file", "-e",
                              manifest["head_commit"] + "^{commit}"], capture_output=True)
    if missing.returncode == 0:
        raise ValueError("Recovery test already had the new commit before reading the bundle")
    bundle = package / "reconstruction.bundle"
    git(repo, "bundle", "verify", str(bundle))
    git(repo, "fetch", "--no-tags", str(bundle), "HEAD:refs/remotes/checkpoint/HEAD",
        "+refs/heads/*:refs/remotes/checkpoint/*", "+refs/tags/*:refs/tags/*")
    git(repo, "checkout", "--detach", manifest["head_commit"])
    if resolve_commit(repo, "HEAD") != manifest["head_commit"]:
        raise ValueError("Restored commit does not match checkpoint")
    count = 0
    for row in manifest["files"]:
        if row["path"].startswith("overlay/"):
            rel = row["path"][len("overlay/"):]
            if sha256(repo / rel) != row["sha256"]:
                raise ValueError(f"Restored source differs: {rel}")
            count += 1
    protected_files(repo, manifest["baseline_commit"], harness_sha)
    for row in manifest["files"]:
        if row["path"].startswith("runs/"):
            # Ignored run artifacts are restored from their explicit snapshot.
            name = row["path"][len("runs/"):]
            target = repo / name
            if target.exists():
                if sha256(target) != row["sha256"]:
                    raise ValueError(f"Run snapshot conflicts with restored tracked file: {name}")
            else:
                _copy_file(package / row["path"], target)
    verification.update({"new_commit_absent_before_bundle_fetch": True,
                         "restored_overlay_files": count, "protected_files_verified": True,
                         "restored_repository": str(repo),
                         "scope": "local verified baseline + archive; no remote clone or scientific acceptance run"})
    return verification


def create_checkpoint(repo: Path, out: Path, *, base: str = BASELINE,
                      include_runs: tuple[str, ...] = (), includes: tuple[tuple[str, Path], ...] = (),
                      harness_sha: str = HARNESS_SHA256) -> dict:
    repo = repo.resolve()
    out = out.resolve()
    if out.exists() or out.is_relative_to(repo):
        raise ValueError("Checkpoint output must be new and outside the repository")
    baseline = resolve_commit(repo, base)
    head = resolve_commit(repo, "HEAD")
    if head == baseline:
        raise ValueError("No reconstruction commit exists above the baseline")
    subprocess.check_call(["git", "-C", str(repo), "merge-base", "--is-ancestor", baseline, head])
    protections = protected_files(repo, baseline, harness_sha)
    dirty = git(repo, "status", "--porcelain", "--untracked-files=no").decode()
    untracked = [name for name in git(repo, "ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")
                 if name and not _derived(name)]
    if dirty or untracked:
        raise ValueError("Commit source changes before preserving a checkpoint; untracked=" + repr(untracked))
    changed = [name for name in git(repo, "diff", "--name-only", "--no-renames", "-z", baseline, head).decode().split("\0") if name]
    run_paths = []
    for relative in include_runs:
        relative = _relative_name(relative)
        source = repo / relative
        if not source.resolve().is_relative_to(repo) or not source.is_dir():
            raise ValueError(f"Run resource must be an existing repository directory: {relative}")
        run_paths.append((relative, source))
    for label, source in includes:
        _relative_name(label)
        if not source.exists() or source.is_symlink():
            raise ValueError(f"External resource is absent or a symlink: {source}")
        if source.resolve() == out.resolve() or out.resolve().is_relative_to(source.resolve()):
            raise ValueError("A resource cannot contain the checkpoint output")
    out.mkdir(parents=True, exist_ok=False)
    payload = out / "payload"
    payload.mkdir()
    deleted = []
    for name in changed:
        _relative_name(name)
        source = repo / name
        if source.exists():
            _copy_file(source, payload / "overlay" / name)
        else:
            deleted.append(name)
    for relative, source in run_paths:
        _copy_resource(source, payload / "runs" / relative)
    for label, source in includes:
        _copy_resource(source.absolute(), payload / "attachments" / label)
    git(repo, "bundle", "create", str(payload / "reconstruction.bundle"), "--all", "HEAD", "^" + baseline)
    (payload / "protected_checks.json").write_text(json.dumps(protections, indent=2) + "\n")
    readme = f"""# Reconstruction checkpoint\n\nThis is newly reconstructed work, not recovered historical Phase 1/2 source.\n\nBaseline: {BASELINE_URL}, commit `{baseline}`.\nCheckpoint HEAD: `{head}`.\n\nThe incremental bundle contains new commits and refs above the baseline. Unchanged upstream files are not duplicated. The overlay contains all committed additions/changes since that baseline; deletions: {json.dumps(deleted)}. Explicit run directories and attachments are separate resource snapshots. Historical attachments must not be reported as new experiment results.\n\n## Restore\n\nVerify every member using MANIFEST.json (or `python tools/preserve_checkpoint.py --verify-only CHECKPOINT.zip`). Clone the upstream repository into a NEW directory, ensure the baseline commit is present, then:\n\n```bash\ngit bundle verify /absolute/path/reconstruction.bundle\ngit fetch /absolute/path/reconstruction.bundle HEAD:refs/remotes/checkpoint/HEAD '+refs/heads/*:refs/remotes/checkpoint/*' '+refs/tags/*:refs/tags/*'\ngit switch --detach {head}\n```\n\nVerify the original data/B0 and harness against protected_checks.json. Copy `runs/` relative to the new repository root; do not overwrite an existing run. Attachments preserve their supplied names and bytes. Use saved dependency locks/wheels to prepare the environment; a Git recovery check does not establish that dependencies are installed or that scientific acceptance passes.\n\nDo not use a local commit or an unverified temporary link as the sole durable backup. This tool only creates/validates files; a separate successful durable save or explicitly authorized remote push is still required.\n"""
    (payload / "RESTORE.md").write_text(readme)
    refs = git(repo, "for-each-ref", "--format=%(objectname) %(refname)").decode().splitlines()
    manifest = {"schema_version": 1, "baseline_commit": baseline, "baseline_url": BASELINE_URL,
                "head_commit": head, "refs": refs, "deleted_paths": deleted,
                "selected_run_directories": list(include_runs), "files": []}
    for path in sorted(payload.rglob("*")):
        if path.is_file():
            manifest["files"].append({"path": path.relative_to(payload).as_posix(),
                                      "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    (payload / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Detect tracked mutations that happened while resources were copied.
    if git(repo, "status", "--porcelain", "--untracked-files=no").strip():
        raise ValueError("Tracked source changed during checkpoint creation")
    protected_files(repo, baseline, harness_sha)
    archive = out / "checkpoint.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(payload.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(payload).as_posix())
    result = restore_check(archive, repo, out / "restore_test", harness_sha)
    result["archive"] = str(archive)
    (out / "restore_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path)
    parser.add_argument("--base", default=BASELINE)
    parser.add_argument("--include-run", action="append", default=[])
    parser.add_argument("--include", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--verify-only", type=Path)
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify_archive(args.verify_only), indent=2))
        return 0
    if args.out is None:
        parser.error("--out is required when creating a checkpoint")
    includes = []
    for item in args.include:
        if "=" not in item:
            parser.error("--include requires NAME=PATH")
        label, path = item.split("=", 1)
        includes.append((label, Path(path)))
    result = create_checkpoint(args.repo, args.out, base=args.base,
                               include_runs=tuple(args.include_run), includes=tuple(includes))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError, zipfile.BadZipFile) as error:
        print(f"Checkpoint failed: {error}", file=sys.stderr)
        sys.exit(1)
