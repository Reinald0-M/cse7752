# Phase 2 experiment

This directory preserves the rebuilt P2 scientific source under `overlay/`. P2 is **not accepted**: independent validation failed the Zn empirical false-positive target, and formal S1 F1 was below 0.90. The default solver at the repository root remains P1.

- [Evaluation report](overlay/docs/rebuilt_phase2_evaluation.md)
- [Source-support transport bound](overlay/docs/PHASE2_SOURCE_SUPPORT_BOUND.md)
- Frozen configuration and failure evidence: `overlay/configs/`
- Source, tests and tools: `overlay/src/`, `overlay/tests/`, `overlay/tools/`

## Restore separately

From the Alfred checkout, create an isolated baseline worktree and apply the P2 overlay:

```bash
git worktree add --detach ../cse7752-phase2 eb407052d00bbc8ca026a202933d7d8e7fbbb5d6
cp -a experiments/phase2/overlay/. ../cse7752-phase2/
```

Use the pinned environment described in the root [environment guide](../../environment/README.md). Regenerate the omitted derived dictionary with `python src/build_dictionary.py` inside the isolated tree and verify it against the preserved provenance. Optional full-window ink products can be regenerated with `src/xrf-inks-reformat.py --emax 25`, writing fresh paths.

Saved evaluation evidence is under `results/phase2/` at the Alfred root. Complete caches and derived data remain in the separately preserved archive; its manifest and restore guide are under `reproducibility/phase2/`. Failed qualification must remain visible during any further evaluation.
