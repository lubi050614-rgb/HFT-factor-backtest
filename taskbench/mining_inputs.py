"""Guard the research calendar, check task manifests, and align FIFO outcomes exactly once."""
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re

import numpy as np
import polars as pl

from arbbench import protocol
from hft_autofactor.explore.gp.probe_adapter import ExternalProbeAdapter
from .frozen import KEY


def _day(x):
    if not isinstance(x, str) or not re.fullmatch(r"\d{8}", x):
        raise ValueError("expected YYYYMMDD")
    date.fromisoformat(x)
    return x


@dataclass(frozen=True)
class Access:
    panel_root: Path
    extra_locks: tuple[Path, ...] = ()

    def check(self, purpose, days):
        if isinstance(days, str):
            raise ValueError("a list of trading days is required")
        days = tuple(map(_day, days))
        months = {"search": ("202607", "202608"), "internal": ("202607", "202608"),
                  "benchmark": ("202609",)}.get(purpose, ())
        if (not days or tuple(sorted(set(days))) != days or
                any(d[:6] not in months or d >= "20260915" for d in days)):
            raise ValueError(f"outside {purpose} calendar or unordered dates")
        # Re-scan on each entry, including in-memory reuse and manifest accesses.
        protocol.guard("panel", days)
        locks = set(self.extra_locks)
        default = self.panel_root/"explore/holdout_locks.jsonl"
        if default.exists():
            locks.add(default)
        locks.update(p for p in protocol.AF.glob(".local_out*/explore/holdout_locks.jsonl")
                     if "daily" not in p.parent.parent.name)
        for path in locks:
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("holdout_dates"), list):
                    raise ValueError("malformed holdout lock")
                blocked = {_day(str(x).replace("-", "")) for x in row["holdout_dates"]}
                if blocked.intersection(days):
                    raise ValueError("locked research date")
        return days


@dataclass(frozen=True)
class Profile:
    codes: tuple[str, ...]
    entry_ms: int = 2
    ttl_s: int = 1
    target_qty: int = 10000

    def __post_init__(self):
        if (not self.codes or len(set(self.codes)) != len(self.codes) or
                any(not re.fullmatch(r"[0-9]{6}", c) for c in self.codes)):
            raise ValueError("invalid universe")
        if any(type(n) is not int or n <= 0 for n in self.selectors().values()):
            raise ValueError("invalid execution profile")

    def selectors(self):
        return dict(entry_ms=self.entry_ms, ttl_s=self.ttl_s, target_qty=self.target_qty)


class Inputs:
    """Accept existing microbench and taskbench input receipts. No implicit date discovery."""
    def __init__(self, access, probe_root, panel_manifest, task_manifest, profile, purpose, days):
        self.access, self.profile, self.purpose = access, profile, purpose
        self.days = access.check(purpose, days)
        self.out_root, self.probe_root = access.panel_root, probe_root
        self.panels = json.loads(panel_manifest.read_text(encoding="utf-8-sig"))
        self.tasks = {}
        for row in json.loads(task_manifest.read_text(encoding="utf-8-sig")):
            key = row["date"], row["code"]
            if key in self.tasks:
                raise ValueError("duplicate task receipt")
            self.tasks[key] = row
        self.receipts = {}
        for day in self.days:
            for code in profile.codes:
                if (day, code) not in self.tasks or day not in self.panels:
                    raise ValueError(f"missing receipt for {day}/{code}")
                t = self.tasks[day, code]
                self.receipts[f"{day}/{code}"] = dict(panel=self.panels[day]["panel_sha256"],
                    features=t["hashes"]["features"], pairs=t["hashes"]["pairs"], valid=t["valid"])

    def check(self):
        self.access.check(self.purpose, self.days)

    def _verified(self, day, path, expected):
        if day not in self.days:
            raise ValueError("partition outside declared stage")
        self.check()
        if protocol.sha(path) != expected:
            raise ValueError(f"input digest mismatch for {path.name}")
        self.check()
        return path

    def parquet_path(self, day):
        if day not in self.days:
            raise ValueError("panel outside declared stage")
        return self._verified(day, self.out_root/"parquet"/f"dt={day}"/"factors.parquet",
                              self.panels[day]["panel_sha256"])

    def panel(self):
        parts = []
        for day in self.days:
            df = pl.read_parquet(self.parquet_path(day))
            if df["date"].cast(pl.String).unique().to_list() != [day]:
                raise ValueError("panel partition mismatch")
            df = df.with_columns(pl.col("instrument").cast(pl.String).str.replace(
                r"(?i)\.(SZ|SH)$", "").alias("code"), pl.col("date").cast(pl.String),
                pl.col("ts_ms").cast(pl.Int64))
            if set(df["code"].unique()) != set(self.profile.codes):
                raise ValueError("panel universe mismatch")
            if df.select("code", "ts_ms").is_duplicated().any() or df["ts_ms"].null_count():
                raise ValueError("nonunique panel time")
            parts.append(df)
        return pl.concat(parts, how="vertical_relaxed").sort("date", "instrument", "ts_ms")

    def partition(self, day, code):
        if day not in self.days or code not in self.profile.codes:
            raise ValueError("unexpected probe partition")
        base = self.probe_root/day/code
        receipt = self.receipts[f"{day}/{code}"]
        def read(name):
            return pl.read_parquet(self._verified(day, base/f"{name}.parquet", receipt[name]))
        features = read("features").select("task_id", "ts_ms", "l3_spread_ticks", "l3_imb")
        pairs = read("pairs")
        for k,v in self.profile.selectors().items():
            pairs = pairs.filter(pl.col(k) == v)
        for table in (features, pairs):
            if (table.height != receipt["valid"] or table.is_empty() or
                    table["task_id"].null_count() or table["task_id"].n_unique() != table.height):
                raise ValueError("missing or duplicate task in partition")
        if features["ts_ms"].n_unique() != features.height:
            raise ValueError("duplicate decision time")
        joined = pairs.join(features, on="task_id", validate="1:1")
        if joined.height != features.height:
            raise ValueError("task key mismatch")
        required = ["maker_qty", "delta_bp", "base_left", "policy_left", "l3_spread_ticks", "l3_imb"]
        for name in required:
            if not np.isfinite(joined[name].cast(pl.Float64).to_numpy()).all():
                raise ValueError(f"unpriced or missing {name}")
        for name in ("maker_qty", "base_left", "policy_left"):
            if joined[name].min() < 0 or joined[name].max() > self.profile.target_qty:
                raise ValueError(f"invalid quantity {name}")
        return joined.with_columns(pl.lit(day).alias("date"), pl.lit(code).alias("code"),
                                   pl.col("ts_ms").cast(pl.Int64))

    def aligned(self, panel):
        task = pl.concat([self.partition(d, c) for d in self.days for c in self.profile.codes],
                         how="vertical_relaxed")
        on = ["date", "code", "ts_ms"]
        grid = task.join(panel.select(on).with_row_index("_row"), on=on, validate="1:1")
        if grid.height != task.height:
            raise ValueError("missing panel match for scheduled probe")
        self.check()
        return grid.sort(KEY)


class TrainingAdapter(ExternalProbeAdapter):
    """Use the legacy objective for training proposals only. Never use for final scoring."""
    def __init__(self, inputs, role):
        if inputs.purpose != "search":
            raise ValueError("training requires search inputs")
        self.inputs = inputs
        super().__init__(inputs.probe_root, role, allowed_train_dates=inputs.days,
                         source="taskbench", **inputs.profile.selectors())

    def _read(self, date, code):
        return self.inputs.partition(date, code)

    def _align(self, keys):
        self.inputs.check()
        super()._align(keys)
        expected = sum(row["valid"] for row in self.inputs.receipts.values())
        if self._grid.height != expected:
            self._keys = None
            raise ValueError("incomplete training probes")

    def evaluate(self, values, panel, label_col, horizon_s):
        self.inputs.check()
        return super().evaluate(values, panel, label_col, horizon_s)
