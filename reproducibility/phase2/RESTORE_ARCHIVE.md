# Reconstruction checkpoint

This is newly reconstructed work, not recovered historical Phase 1/2 source.

Baseline: https://github.com/Reinald0-M/cse7752, commit `eb407052d00bbc8ca026a202933d7d8e7fbbb5d6`.
Checkpoint HEAD: `826b22ebc691a49285855e9a15e62f6f6db10720`.

The incremental bundle contains new commits and refs above the baseline. Unchanged upstream files are not duplicated. The overlay contains all committed additions/changes since that baseline; deletions: []. Explicit run directories and attachments are separate resource snapshots. Historical attachments must not be reported as new experiment results.

## Restore

Verify every member using MANIFEST.json (or `python tools/preserve_checkpoint.py --verify-only CHECKPOINT.zip`). Clone the upstream repository into a NEW directory, ensure the baseline commit is present, then:

```bash
git bundle verify /absolute/path/reconstruction.bundle
git fetch /absolute/path/reconstruction.bundle HEAD:refs/remotes/checkpoint/HEAD '+refs/heads/*:refs/remotes/checkpoint/*' '+refs/tags/*:refs/tags/*'
git switch --detach 826b22ebc691a49285855e9a15e62f6f6db10720
```

Verify the original data/B0 and harness against protected_checks.json. Copy `runs/` relative to the new repository root; do not overwrite an existing run. Attachments preserve their supplied names and bytes. Use saved dependency locks/wheels to prepare the environment; a Git recovery check does not establish that dependencies are installed or that scientific acceptance passes.

Do not use a local commit or an unverified temporary link as the sole durable backup. This tool only creates/validates files; a separate successful durable save or explicitly authorized remote push is still required.
