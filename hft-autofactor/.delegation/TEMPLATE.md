# Task <ID> — <one-line title>

## Goal
<What must be true when done. Outcome, not steps.>

## Context (read first)
- Files to read: <absolute or repo-relative paths>
- Related docs: <docs/knowledge/...>
- Hard constraints: see AGENTS.md (read-only raw data, max_workers<=4, no GPU, append-only docs).

## Scope
- MAY edit: <explicit file list / globs>
- MUST NOT edit: <e.g. explore/gp/* frozen files, holdout.py semantics, cpp compile flags>

## Requirements
1. <precise, testable requirement>
2. ...

## Acceptance (all must pass; report actual output)
- [ ] `pytest python/tests/<specific tests> -q` passes
- [ ] New tests added for: <behaviours>
- [ ] <extra check, e.g. ledger line count increases by N after run>

## Out of scope
- <things not to touch / not to "improve">

## Report format (write as your final message)
- Files changed (path + one line each)
- Commands run + pass/fail counts (paste real output tail)
- Deviations from the spec and why
- Open questions / risks
