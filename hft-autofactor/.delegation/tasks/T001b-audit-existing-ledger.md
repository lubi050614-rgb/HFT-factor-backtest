# Task T001b — Verify and close gaps in the EXISTING trial-ledger / dev_test audit implementation

## Background
HEAD (f210ef5) already contains an implementation: `explore/dev_audit.py` (DevTestAuditLog, record_touch,
log_retroactive_estimate), `_locked_jsonl.py`, `TrialLedger.log_retroactive_estimate` / `n_trials` in `eval/gating.py`,
call sites in explore/blend.py, explore/screen.py, explore/gp/{engine,pysr_search,orchestrator}.py,
tests in python/tests/test_trial_ledger_and_dev_audit.py. DO NOT rewrite it. Your job is to verify it against the goal and fix only real gaps.

## Goal
Every GP / PySR / campaign / LLM-proposal search contributes its effective trial count to the shared `trial_ledger.jsonl`
(so `t_hurdle`, DSR and `evaluate_holdout` use an honest N), and every dev_test read is counted in `dev_test_audit.jsonl`.

## Context (read first)
- python/hft_autofactor/eval/gating.py (TrialLedger)
- python/hft_autofactor/explore/{dev_audit,holdout,blend,screen,layout}.py, python/hft_autofactor/_locked_jsonl.py
- python/hft_autofactor/explore/gp/{engine,pysr_search,orchestrator,memory,cli,fitness}.py
- python/tests/test_trial_ledger_and_dev_audit.py
- docs/knowledge/05-factor-selection-gating.md §3, §10

## Python interpreter
`python` is not on PATH in this shell. Find one that has polars/numpy/pyarrow/pytest
(try `.venv_pysr\Scripts\python.exe`, a conda env named `autofactor`, or `py -3`). Report which one you used.

## Requirements (audit checklist — answer each with file:line evidence, then fix only what fails)
1. Does `run_gp_search`, `run_pysr_search` and `run_campaign` each write the search's effective trials
   (`gp_effective_trials` / `pysr_effective_trials`) into the SHARED `TrialLedger` (not only the per-run JSON report / memory)?
   Does `TrialLedger.n_trials()` include these? If not, add it with minimal diff.
2. Does `evaluate_holdout` read the N that includes search trials (same ledger file path as the searches write to)?
   Check the path resolution is identical (cfg.reports_dir/trial_ledger.jsonl vs per-run out roots such as `.local_out_iopv_74d/reports`).
3. Are LLM-proposal rounds (orchestrator) counted, with model name / prompt hash in metadata when available?
4. Is every code path that computes dev_test / inner_val metrics covered by `record_touch`
   (gp fitness, pysr_blend, blend, screen, holdout dev stats)? List any uncovered path; wire a call only where missing.
5. Windows safety of `locked_file` (msvcrt) under concurrent writers — confirm via existing test; do not redesign.
6. Provide a CLI or documented function call to append a post-hoc backfill record (existing `log_retroactive_estimate`);
   if no CLI entry exists, add `python -m hft_autofactor.explore ledger-backfill ...` (thin wrapper, no numbers hard-coded).

## Scope
- MAY edit: files listed under Context (only the minimal lines needed), python/tests/test_trial_ledger_and_dev_audit.py (add tests for any gap fixed),
  docs/knowledge/05-factor-selection-gating.md (append-only subsection + changelog line, only if you changed behaviour).
- MUST NOT edit: search algorithms, operators, loss functions, gate thresholds, holdout decision logic, config/gating_v3.yaml.

## Acceptance
- [ ] Baseline first: run `pytest python/tests/test_trial_ledger_and_dev_audit.py -q` and report pass/fail counts BEFORE any edit.
- [ ] After edits: same test file passes; then run full `pytest python -q` and report counts vs baseline (no new failures).
- [ ] For each of requirements 1–6: one line "OK (evidence file:line)" or "FIXED (what/why)".

## Report format (final message)
Interpreter used; baseline vs after test counts (real output tail); checklist table; files changed; deviations; open risks.
