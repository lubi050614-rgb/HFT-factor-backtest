from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from .ast_node import canonical_key, depth, validate, walk
from .operators import EvalContext, eval_2d
from .splits import (TRAIN_START, TRAIN_END, VAL_START, VAL_END, HOLDOUT_START,
                     HOLDOUT_END, assert_not_holdout, iso)
from .types import BARRA_COLUMNS, DAILY_COLUMN_TYPES

UNIVERSES = ("all_a", "all_a_no_bjs", "all_a_liquid", "csi300", "csi500", "csi1000", "csi2000")
ID = "order_book_id"
DATE = "trade_date"


def universe_expr(universe, available_cols=None):
    if universe not in UNIVERSES:
        raise ValueError(f"Unknown universe {universe}")
    if universe.startswith("csi"):
        return pl.col("in_" + universe)
    if universe == "all_a_no_bjs":
        return ~pl.col(ID).str.contains(r"\.(XBSE|BJS|BJSE|BJ)$")
    if universe == "all_a_liquid":
        liquid = pl.col("turnover_20d_mean") >= 30_000_000
        if available_cols is not None and "circ_mkt_cap" in available_cols:
            cap = pl.col("circ_mkt_cap")
            liquid &= cap.is_null() | (cap >= 3_000_000_000)
        return liquid
    return pl.lit(True)


@dataclass
class DailyPanel:
    dates: tuple[str, ...]
    instruments: tuple[str, ...]
    industry_codes: np.ndarray
    data: dict[str, np.ndarray]
    tradable_mask: np.ndarray
    entry_mask: np.ndarray
    eval_row_mask: np.ndarray
    memo_budget_mb: float = 256
    barra_exposures: np.ndarray | None = None
    barra_names: tuple[str, ...] = ()
    memo: OrderedDict = field(default_factory=OrderedDict, init=False)

    @classmethod
    def from_dataframe(cls, df, *, horizon_d=5, universe="all_a", eval_dates=None,
                       allowed_columns=None, allow_holdout=False, holdout_unlock_token=None,
                       memo_budget_mb=256):
        if "date" in df.columns and DATE not in df.columns:
            df = df.rename({"date": DATE})
        date_text = pl.col(DATE).cast(pl.String).str.slice(0, 10)
        df = df.with_columns(date_text.str.replace(r"^(\d{4})(\d{2})(\d{2})$", "${1}-${2}-${3}"))
        dates = tuple(sorted(map(iso, df[DATE].unique())))
        auth = dict(allow_holdout=allow_holdout, holdout_unlock_token=holdout_unlock_token)
        assert_not_holdout(dates, **auth)
        targets = dates if eval_dates is None else tuple(map(iso, eval_dates))
        assert_not_holdout(targets, **auth)
        cols = set(DAILY_COLUMN_TYPES if allowed_columns is None else allowed_columns)
        keep = [c for c in df.columns if (c in cols and c in DAILY_COLUMN_TYPES)
                or c.startswith("fwd_open_ret_")]
        return cls._assemble(dates, targets, df.select(ID).unique(), [df], keep,
                             universe, memo_budget_mb, df.columns)

    @classmethod
    def _assemble(cls, dates, targets, ids, frames, cols, universe, budget, available):
        instruments = tuple(sorted(ids[ID].to_list()))
        if not dates or not instruments:
            raise ValueError("Empty daily panel")
        shape = len(dates), len(instruments)
        data = {col: np.full(shape, np.nan) for col in cols}
        barra_names = tuple(c for c in BARRA_COLUMNS if c in available)
        barra = np.full((*shape, len(barra_names)), np.nan, np.float32) if barra_names else None
        tradable = np.zeros(shape, bool)
        entry = np.zeros(shape, bool)
        industries = np.full(len(instruments), -1, np.int32)
        mapping = {}
        id_index = pl.DataFrame({ID: instruments}).with_row_index("_j")
        day_index = pl.DataFrame({DATE: dates}).with_row_index("_i")
        for df in frames:
            if df.is_empty():
                continue
            ij = df.select(DATE, ID).join(day_index, on=DATE, how="left", maintain_order="left")
            ij = ij.join(id_index, on=ID, how="left", maintain_order="left")
            if ij.select(pl.struct("_i", "_j").is_duplicated().any()).item():
                raise ValueError("Duplicate stock-date in daily panel")
            idx = (ij["_i"].to_numpy(), ij["_j"].to_numpy())
            suspended = (df["is_suspended"].cast(pl.Boolean).fill_null(False).to_numpy()
                         if "is_suspended" in df.columns else None)
            for k, col in enumerate(barra_names):
                if col in df.columns:
                    barra[idx[0], idx[1], k] = df[col].cast(pl.Float32).to_numpy()
            for col in cols:
                if col not in df.columns:
                    continue
                values = df[col].cast(pl.Float64).to_numpy()
                valid = np.isfinite(values)
                if suspended is not None and col in DAILY_COLUMN_TYPES:
                    valid &= ~suspended
                data[col][idx] = np.where(valid, values, np.nan)
            active = pl.col("is_tradable").cast(pl.Boolean) & universe_expr(universe, df.columns)
            buy = pl.col("can_buy_t1_open").cast(pl.Boolean) if "can_buy_t1_open" in df.columns else pl.lit(False)
            masks = df.select(active.fill_null(False).alias("t"), (active & buy).fill_null(False).alias("e"))
            tradable[idx], entry[idx] = masks["t"].to_numpy(), masks["e"].to_numpy()
            if "industry_code" in df.columns:
                meta = df.select(ID, "industry_code").drop_nulls().unique(ID, keep="first")
                for j, code in meta.join(id_index, on=ID).select("_j", "industry_code").iter_rows():
                    if industries[j] == -1 and str(code) not in ("", "-1", "nan"):
                        industries[j] = mapping.setdefault(str(code), len(mapping))
            del df, ij, masks
        return cls(dates, instruments, industries, data, tradable, entry,
                   np.isin(dates, targets), budget, barra, barra_names)

    @classmethod
    def load_dir(cls, panel_dir, *, split="train", horizon_d=5, universe="all_a",
                 warmup_days=140, allow_holdout=False, holdout_unlock_token=None,
                 allowed_columns=None, memo_budget_mb=256):
        start, end = {"train": (TRAIN_START, TRAIN_END), "val": (VAL_START, VAL_END),
                      "holdout": (HOLDOUT_START, HOLDOUT_END)}[split]
        auth = dict(allow_holdout=allow_holdout, holdout_unlock_token=holdout_unlock_token)
        assert_not_holdout([start, end], **auth)
        if warmup_days < 0:
            raise ValueError("Negative warmup")
        first = int(start[:4]) - int(split != "train" and warmup_days > 0)
        paths = [Path(panel_dir) / f"panel_{y}.parquet" for y in range(first, int(end[:4])+1)]
        scans = [pl.scan_parquet(p).with_columns(pl.col(DATE).cast(pl.String)) for p in paths if p.is_file()]
        if not scans:
            raise FileNotFoundError(f"No yearly files for {split}")
        days = sorted({iso(d) for s in scans for d in s.select(DATE).unique().collect()[DATE]})
        assert_not_holdout(days, **auth)
        targets = tuple(d for d in days if start <= d <= end)
        if not targets:
            raise ValueError(f"No evaluation dates for {split}")
        prefix = tuple(d for d in days if d < start)[-warmup_days:] if warmup_days else ()
        dates = prefix + targets
        scans = [s.filter(pl.col(DATE).is_between(pl.lit(dates[0]), pl.lit(end))) for s in scans]
        ids = pl.concat([s.select(ID).unique().collect() for s in scans]).unique()
        schemas = [s.collect_schema().names() for s in scans]
        names = dict.fromkeys(c for schema in schemas for c in schema)
        wanted = set(DAILY_COLUMN_TYPES if allowed_columns is None else allowed_columns)
        labels = {f"fwd_open_ret_{h}d" for h in (1, horizon_d)}
        cols = [c for c in names if (c in wanted and c in DAILY_COLUMN_TYPES) or c in labels]
        fields = set(cols) | {DATE, ID, "is_tradable", "can_buy_t1_open", "industry_code", "is_suspended",
                              "in_" + universe, "turnover_20d_mean", "circ_mkt_cap", *BARRA_COLUMNS}
        frames = (s.select([c for c in schema if c in fields]).collect()
                  for s, schema in zip(scans, schemas))
        panel = cls._assemble(dates, targets, ids, frames, cols, universe, memo_budget_mb, names)
        # Year files can contain outcomes realized in the next split.
        for h in (1, horizon_d):
            key = f"fwd_open_ret_{h}d"
            if key in panel.data:
                panel.data[key][-h-1:] = np.nan
        panel.entry_mask[-1] = False
        return panel

    def evaluate(self, node):
        validate(node, depth(node), len(list(walk(node))), len(DAILY_COLUMN_TYPES), node.out_type)
        context = EvalContext(self.tradable_mask, self.industry_codes, self.barra_exposures)
        return self._visit(node, context)

    def _visit(self, node, context):
        # Avoid a recursive closure retaining a full panel between benchmark splits.
        if node.window is not None:
            return node.window
        if node.col:
            return self.data[node.col]
        key = canonical_key(node)
        if key in self.memo:
            self.memo.move_to_end(key)
            return self.memo[key]
        result = eval_2d(node.op, [self._visit(c, context) for c in node.children], context)
        budget = self.memo_budget_mb * 1024**2
        if result.nbytes <= budget:
            while sum(a.nbytes for a in self.memo.values()) + result.nbytes > budget:
                self.memo.popitem(last=False)
            self.memo[key] = result
        return result

    def prefix_slice(self, end_idx):
        """Inclusive trading-date endpoint."""
        s = slice(0, end_idx+1)
        return DailyPanel(self.dates[s], self.instruments, self.industry_codes,
                          {k: v[s] for k, v in self.data.items()}, self.tradable_mask[s],
                          self.entry_mask[s], self.eval_row_mask[s], self.memo_budget_mb,
                          None if self.barra_exposures is None else self.barra_exposures[s],
                          self.barra_names)
