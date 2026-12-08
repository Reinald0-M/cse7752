# cse7752 agent brief

How to use:
1. Copy this folder into the root of the cse7752 repo (it is self-contained; paths inside are relative to it).
2. Start the coding agent at the repo root and give it the launcher prompt below.

Launcher prompt:

    Read cse7752_agent_brief/AGENT_TASK.md and every file it lists under "Read first", then carry out the task.
    Begin with Phase 0 and PLAN.md, then stop and show me PLAN.md before writing any code.
    Follow the ground rules strictly: B0 stays unchanged, existing data files are never overwritten,
    the acceptance harness is not edited, and no reference values are invented.

Contents:
- AGENT_TASK.md: the task: phases, interfaces, acceptance criteria, report
- materials/FINDINGS.md: defects and evidence with numbers
- materials/eval/acceptance_eval.py: independent acceptance harness (the referee)
- materials/reference/: prototype scripts that produced the evidence, plus a contract stub
- materials/data_notes/line_energies_xraylib.csv: line/edge energies for the 70 dictionary elements
