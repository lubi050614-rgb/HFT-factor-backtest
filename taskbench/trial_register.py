"""Append-only taskbench experiment ledger shared across isolated output directories."""
from datetime import datetime, timezone
from pathlib import Path

from arbbench import protocol
from hft_autofactor._locked_jsonl import append_entry, entries, locked_file


def ledger_path():
    # Jobs dispatched with remote_run get separate source trees but a common SSD.
    base = Path.home()/"projects/ETFbacktest"
    if protocol.ROOT.is_relative_to(base/".tmp_disk"):
        return base/".hft-runtime/taskbench/trials.jsonl"
    return protocol.RESULT/"taskbench_trials.jsonl"


def register(event, study, **fields):
    from .frozen import digest
    path = ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(event=event, utc=datetime.now(timezone.utc).isoformat(),
                  run=str(study.folder.resolve()), plan=digest(study.plan), role=study.role,
                  purpose=study.plan["purpose"], train=list(study.train_days),
                  inner=list(study.inner_days), test=list(study.test_days), **fields)
    with locked_file(path) as handle:
        history = list(entries(handle))
        if any(not r or r.get("event") not in ("start", "arm", "freeze", "attempt", "score", "failed")
               or not isinstance(r.get("test"), list) for r in history):
            raise ValueError("unreadable trial ledger")
        prior = [r for r in history if r["event"] == "attempt" and
                 set(r["test"]).intersection(study.test_days)]
        if event == "attempt" and record["purpose"] == "benchmark" and prior:
            raise ValueError("benchmark dates already reserved across studies")
        record["sequence"] = len(history)+1
        record["prior_overlapping_attempts"] = len(prior)
        for key in ("planned_slots", "raw_slots", "weighted_trials", "inner_checks", "score_rules"):
            record["total_"+key] = sum(r.get(key, 0) for r in history) + record.get(key, 0)
        append_entry(handle, record)
    return record
