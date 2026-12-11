"""Durable accounting for repeated use of development validation splits."""
import time
from collections.abc import Sequence
from pathlib import Path

from .._locked_jsonl import append_entry, entries, locked_file
from ..config import PipelineConfig
from .layout import dev_test_audit_path, sanitize_for_json


def _summary(records, dates):
    total = split = candidates = 0
    by_caller = {}
    for entry in records:
        if entry is None:
            continue
        touches = int(entry.get("n_touches_weight", 1))
        total += touches
        if dates is None or entry.get("val_dates") == dates:
            split += touches
        candidates += int(entry.get("n_candidates_evaluated", 0))
        caller = entry.get("caller", "unknown")
        by_caller[caller] = by_caller.get(caller, 0) + touches
    return dict(total_touches=total, split_touches=split,
                total_candidates_evaluated=candidates, by_caller=by_caller)


class DevTestAuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_config(cls, cfg: PipelineConfig) -> "DevTestAuditLog":
        return cls(dev_test_audit_path(cfg))

    def _record(self, caller, identifier, horizon_s, val_dates, n_candidates_evaluated,
                metadata, touches=1, backfill_id=None):
        with locked_file(self.path) as fh:
            if backfill_id is not None:
                if any(e and e.get("backfill_id") == backfill_id for e in entries(fh)):
                    return None
                fh.seek(0)
            touches = int(touches)
            candidates = int(n_candidates_evaluated)
            if touches < 1:
                raise ValueError("n_touches_estimated must be positive")
            if candidates < 0:
                raise ValueError("n_candidates_evaluated must be nonnegative")
            dates = sorted(str(d) for d in set(val_dates))
            counts = _summary(entries(fh), dates)
            entry = dict(ts=time.time(), caller=caller, identifier=identifier, horizon_s=int(horizon_s),
                         val_dates=dates, n_candidates_evaluated=candidates,
                         touch_seq=counts["total_touches"] + touches,
                         split_touch_count=counts["split_touches"] + touches,
                         cumulative_candidates_evaluated=counts["total_candidates_evaluated"] + candidates,
                         post_hoc_estimate=backfill_id is not None, metadata=sanitize_for_json(metadata or {}))
            if backfill_id is not None:
                entry.update(backfill_id=backfill_id, n_touches_weight=touches)
            append_entry(fh, entry)
            return entry

    def record_touch(self, *, caller: str, identifier: str, horizon_s: int, val_dates: Sequence[str],
                     n_candidates_evaluated: int = 1, metadata: dict | None = None) -> dict:
        return self._record(caller, identifier, horizon_s, val_dates, n_candidates_evaluated, metadata)

    def log_retroactive_estimate(
        self, backfill_id: str, *, caller: str = "retroactive_post_hoc_estimate",
        identifier: str, horizon_s: int, val_dates: Sequence[str], n_touches_estimated: int = 1,
        n_candidates_evaluated: int = 1, metadata: dict | None = None,
    ) -> bool:
        if not isinstance(backfill_id, str) or not backfill_id.strip():
            raise ValueError("backfill_id must be nonempty")
        return self._record(caller, identifier, horizon_s, val_dates, n_candidates_evaluated,
                            metadata, n_touches_estimated, backfill_id) is not None

    def summary(self, val_dates: Sequence[str] | None = None) -> dict:
        dates = None if val_dates is None else sorted(str(d) for d in set(val_dates))
        if not self.path.is_file():
            return _summary([], dates)
        with locked_file(self.path, read_only=True) as fh:
            return _summary(entries(fh), dates)
