"""End-to-end truncation prefix mask test for the Python ingest & synthetic IOPV layer.

Mirrors the C++ engine mask_test contract: truncating raw L2 quote/order/trade
tables (including constituent stock quotes used for synthetic IOPV) at any
cutoff ``t_cut`` must yield bit-for-bit identical values on ALL non-label
feature columns for every row with ``ts_ms <= t_cut``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

import numpy as np
import polars as pl

from ..etfbacktest_ingest import build_day_parquet
from ..ingest import LABEL_PREFIXES

DEFAULT_CUTOFFS_MS: tuple[int, ...] = (
    35_100_000,  # 09:45:00 (AM early)
    39_600_000,  # 11:00:00 (AM late)
    48_600_000,  # 13:30:00 (PM early)
    52_200_000,  # 14:30:00 (PM late)
)


@dataclass
class IngestMaskReport:
    date: str
    cutoffs_ms: list[int]
    checked_columns: list[str]
    mismatches: list[dict]
    passed: bool


def _truncate_raw_day(src_day: Path, dst_day: Path, cutoff_ms: int) -> None:
    dst_day.mkdir(parents=True, exist_ok=True)
    for table in ("quote", "order", "trade"):
        src = src_day / f"{table}.parquet"
        if not src.is_file():
            continue
        df = pl.read_parquet(src)
        local = pl.col("ts").dt.replace_time_zone(None)
        ms = (local - local.dt.truncate("1d")).dt.total_milliseconds()
        df.filter(ms <= cutoff_ms).write_parquet(dst_day / f"{table}.parquet")


def _compare_prefix_bit_exact(
    full_df: pl.DataFrame,
    trunc_df: pl.DataFrame,
    cutoff_ms: int,
    check_cols: Sequence[str],
) -> list[dict]:
    full_pre = full_df.filter(pl.col("ts_ms") <= cutoff_ms).sort(["instrument", "ts_ms"])
    trunc_pre = trunc_df.filter(pl.col("ts_ms") <= cutoff_ms).sort(["instrument", "ts_ms"])
    mismatches: list[dict] = []
    if full_pre.height != trunc_pre.height:
        mismatches.append({
            "cutoff_ms": cutoff_ms,
            "column": "__row_count__",
            "full_rows": full_pre.height,
            "trunc_rows": trunc_pre.height,
        })
        return mismatches
    if full_pre.height == 0:
        return mismatches
    for col in check_cols:
        a = full_pre[col].to_numpy()
        b = trunc_pre[col].to_numpy()
        if np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
            equal = np.array_equal(a, b, equal_nan=True)
        else:
            equal = np.array_equal(a, b)
        if not equal:
            max_diff = None
            if np.issubdtype(a.dtype, np.floating):
                both = np.isfinite(a) & np.isfinite(b)
                if np.any(both):
                    max_diff = float(np.max(np.abs(a[both] - b[both])))
            mismatches.append({
                "cutoff_ms": cutoff_ms,
                "column": col,
                "max_abs_diff": max_diff,
            })
    return mismatches


def run_ingest_prefix_mask_test(
    day_dir: Path,
    *,
    instruments: Sequence[str],
    cutoffs_ms: Sequence[int] = DEFAULT_CUTOFFS_MS,
    horizons: Sequence[int] = (15, 60, 300),
    universe: str = "all",
    index_weight_csv: Path | None = None,
    instrument_etf_csv: Path | None = None,
) -> IngestMaskReport:
    """Run full-day vs truncated-day ingest across cutoffs and assert bit-exact prefix invariance."""
    day_dir = Path(day_dir).resolve()
    date = day_dir.name
    with TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        full_out = tmp_root / "full_out"
        full_path = build_day_parquet(
            day_dir,
            full_out,
            instruments=list(instruments),
            horizons=horizons,
            overwrite=True,
            universe=universe,
            index_weight_csv=index_weight_csv,
            instrument_etf_csv=instrument_etf_csv,
        )
        full_df = pl.read_parquet(full_path)
        check_cols = [
            c for c in full_df.columns
            if not c.startswith(LABEL_PREFIXES)
        ]
        mismatches: list[dict] = []
        used_cutoffs: list[int] = []
        for idx, cutoff_ms in enumerate(cutoffs_ms):
            cut = int(cutoff_ms)
            used_cutoffs.append(cut)
            trunc_src = tmp_root / f"trunc_src_{idx}" / date
            trunc_out = tmp_root / f"trunc_out_{idx}"
            _truncate_raw_day(day_dir, trunc_src, cut)
            trunc_path = build_day_parquet(
                trunc_src,
                trunc_out,
                instruments=list(instruments),
                horizons=horizons,
                overwrite=True,
                universe=universe,
                index_weight_csv=index_weight_csv,
                instrument_etf_csv=instrument_etf_csv,
            )
            trunc_df = pl.read_parquet(trunc_path)
            mismatches.extend(_compare_prefix_bit_exact(full_df, trunc_df, cut, check_cols))

    return IngestMaskReport(
        date=date,
        cutoffs_ms=used_cutoffs,
        checked_columns=check_cols,
        mismatches=mismatches,
        passed=len(mismatches) == 0,
    )
