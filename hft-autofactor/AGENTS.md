# AGENTS.md — rules for Codex (implementer role)

You are the **implementer**. A separate planner agent (Claude) designs tasks and reviews your diff.
You receive a task spec on stdin (format: `.delegation/TEMPLATE.md`).

## Workflow
1. Read the spec and every file listed under "Context" before editing.
2. Edit only files under "MAY edit". If you need anything else, stop and say so in your report.
3. Run the acceptance commands and paste the **real** output tail. Never claim a pass you did not observe.
4. Do not commit, push, or change git config. The planner/user commits.
5. End with the report in the spec's "Report format" as your final message.

## Hard rules (from README, non-negotiable)
- `/data/sse`, `/data/szse` are read-only. Never write, delete or move them.
- Do not touch `~/hft_etf`, `~/hft_etf-exp`, `/data/data_lzt`.
- `max_workers <= 4`; no GPU.
- Docs under `docs/knowledge/` are **append-only** (add to the end of the relevant section + changelog).
- Do not change C++ compile flags (`-O2 -fno-fast-math -ffp-contract=off`) or the 37-column schema.
- Feature freeze: do NOT add new GP/PySR operators, search algorithms or LLM orchestration.
- Never read, open, or compute statistics on the daily-frequency holdout or on `holdout_locks.jsonl`-locked dates
  except through `evaluate_holdout`.
- Never "fix" a failing test by weakening it; report the failure instead.

## Style
- Match existing code conventions (python 3.11, polars/numpy/pyarrow/pyyaml; pytest under `python/tests`).
- Minimal diffs. No drive-by refactors, no new dependencies without asking.
