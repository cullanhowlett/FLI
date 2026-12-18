# FLI — agent guide

Fork of [hsimonfroy/benchmark-field-level](https://github.com/hsimonfroy/benchmark-field-level) (`upstream`). Package
`flbench`. Goal: field-level reconstruction of the initial density field from late-time tracer positions and velocities;
validated on synthetic N-body truths, then AbacusSummit halos against their initial conditions.

## Where things are
- `docs/KNOWLEDGE.md`: what earlier work established (pitfalls, findings, numbers). Read it before planning.
- `docs/plans/`: roadmap and implementation plans (frozen slice contracts). The current plan is the contract.
- `HANDOFF.md` (repo root, git-ignored): continuation state between sessions.
- Branch `archive/v0-exploration` / tag `v0-exploration`: the exploratory code, for reference only
  (`git show v0-exploration:<path>`). Never merge it; port ideas only through a planned slice.

## Workflow (ai-agent-coder, Mode A, checkpointed)
- Chain: implementation-plan -> scoped-implementation -> lint -> drift-audit -> code-review -> commit; handoff at
  session boundaries, report at the end of a plan. Call skills explicitly.
- Cullan holds the gates: approval-flagged slices and every commit need his go-ahead.
- Claude Code runs in the repo on Cullan's laptop and runs pytest, ruff and short scripts itself in the conda env `FLI`
  (CPU JAX). Cullan runs the long validation runs (e.g. the full T1 run) and all NERSC jobs. Validation evidence is the
  command output, output files or logs Claude reads, never a description of them.
- Reviewers: self-audit by default, with provenance recorded; an independent read-only subagent when the launcher asks.
- Lint: ruff, run locally in the `FLI` env; report gaps as uncovered.

## Conventions
- Concise code, no docstring bloat; lines up to ~130 characters; helpers/comprehensions over repetition.
- Complete rewrites over incremental patches when refactoring.
- Tests are explicit acceptance checks (numbers and tolerances in the plan), not visual inspection alone.
- Keep CLAUDE.md lean; findings go in `docs/KNOWLEDGE.md`, plans in `docs/plans/`.
