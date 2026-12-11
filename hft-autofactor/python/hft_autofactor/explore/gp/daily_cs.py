"""Daily temporal evaluation with date-wise cross-sectional scoring."""
from collections import OrderedDict
from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl

from ...eval.ic import label_column, spearman
from ..causality import PanelCausalityReport, PanelPrefixDiff, choose_panel_cutoffs
from .fitness import _sample, _unit_vector
from .pysr_ts import _SearchPanel
from .types import COLUMN_TYPES, ColType

PANEL_MODES: tuple[str, ...] = ("intraday", "daily_cs")
DEFAULT_DAILY_COLUMN_TYPES: dict[str, ColType] = {
    **dict.fromkeys("close_px vwap_px adj_close_px settle_px".split(), ColType.PX),
    **dict.fromkeys(("daily_volume daily_amount turnover_rate open_interest mkt_cap daily_rv daily_range "
                     "daily_spread amihud_illiq daily_cancel_ratio daily_trade_count").split(), ColType.MAG),
    **dict.fromkeys(("ret_1d ret_5d intraday_ret overnight_ret daily_oir daily_wdi daily_ofi daily_trade_imb "
                     "daily_sweep_imb daily_large_net daily_cancel_imb net_inflow_ratio basis_spread").split(), ColType.DIR),
}


def register_daily_column_types(extra: Mapping[str, ColType | str] | None = None) -> dict[str, ColType]:
    registered = DEFAULT_DAILY_COLUMN_TYPES.copy()
    for name, value in (extra or {}).items():
        kind = ColType[value] if value in ColType.__members__ else ColType(value)
        if kind == ColType.WIN or registered.get(name, kind) != kind:
            raise ValueError(f"conflicting ColType for {name}")
        registered[name] = kind
    for name, kind in registered.items():
        if COLUMN_TYPES.get(name, kind) != kind:
            raise ValueError(f"conflicting ColType for {name}")
    COLUMN_TYPES.update(registered)
    return registered


def daily_cs_rank_target(panel: pl.DataFrame, label_col: str, *, mask: np.ndarray | None = None) -> np.ndarray:
    label = pl.col(label_col)
    valid = label.is_finite()
    if mask is not None:
        if mask.shape != (panel.height,):
            raise ValueError("mask length must match panel height")
        valid = valid & pl.Series(mask)
    finite = panel.select("date", pl.when(valid).then(label).alias("finite"))
    ranks = finite.select("date", pl.col("finite").rank("average").over("date").alias("rank"))
    rank = pl.col("rank")
    std = rank.std(ddof=0).over("date")
    return ranks.select(pl.when(std > 1e-12).then((rank - rank.mean().over("date")) / std)).to_series().to_numpy()


def _check_unique(panel):
    if panel.select("date", "instrument").is_duplicated().any():
        raise ValueError("daily_cs expects at most one row per (date, instrument)")


def compute_daily_prototype_column(panel: pl.DataFrame, proto) -> pl.DataFrame:
    _check_unique(panel)
    ordered = panel.with_row_index("__row_idx").sort("instrument", "date")
    parts = [part.with_columns(proto.compute(part).cast(pl.Float64).alias(proto.name))
             for part in ordered.partition_by("instrument", maintain_order=True)]
    return pl.concat(parts).sort("__row_idx").drop("__row_idx")


def daily_panel_prefix_check(panel: pl.DataFrame, proto, *, k: int = 4, seed: int = 42,
                             atol: float = 1e-12, rtol: float = 1e-12) -> PanelCausalityReport:
    """Truncate-and-recompute causality check across trading dates (1e-12 tolerance absorbs 1-ULP SIMD vs scalar tail)."""
    _check_unique(panel)
    if panel.is_empty():
        raise ValueError("daily_panel_prefix_check: panel is empty")
    key_cols = ["date", "instrument", "ts_ms"]
    base = panel.with_columns(pl.lit(0, dtype=pl.Int64).alias("ts_ms"))
    full_aug = compute_daily_prototype_column(base, proto).sort(key_cols)
    points = choose_panel_cutoffs(base, k=k, seed=seed)
    diffs: list[PanelPrefixDiff] = []
    for cutoff in points:
        f_scoped = full_aug.filter(cutoff.scope_expr()).sort(key_cols)
        t_scoped = compute_daily_prototype_column(base.filter(cutoff.scope_expr()), proto).sort(key_cols)
        f_keys = list(zip(f_scoped["date"].to_list(), f_scoped["instrument"].to_list(), f_scoped["ts_ms"].to_list()))
        t_keys = list(zip(t_scoped["date"].to_list(), t_scoped["instrument"].to_list(), t_scoped["ts_ms"].to_list()))
        first_diff = None
        if f_keys != t_keys:
            first_diff = "row key order/identity mismatch between full and truncated daily scope"
        else:
            a = f_scoped[proto.name].to_numpy().astype(np.float64)
            b = t_scoped[proto.name].to_numpy().astype(np.float64)
            if not np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=True):
                bad = np.flatnonzero(~np.isclose(a, b, atol=atol, rtol=rtol, equal_nan=True))
                i = int(bad[0])
                d, inst, _ = f_keys[i]
                first_diff = f"value mismatch at date={d} instrument={inst} col={proto.name}: full={a[i]!r} trunc={b[i]!r}"
        diffs.append(PanelPrefixDiff(identical=first_diff is None, n_rows_scope=len(f_keys), first_diff=first_diff))
    return PanelCausalityReport(prototype=proto.name, points=points, diffs=diffs, passed=all(d.identical for d in diffs))


class DailyCSPanel(_SearchPanel):
    """Extra library arrays must follow sorted (instrument, date) order."""

    def __init__(self, panel, allowed_columns, library_factors, horizon_s=86400, *,
                 label_col=None, eval_dates: Sequence[str] | None = None, extra_library_arrays=None, min_cs_size=3):
        self.label = label_col or label_column(horizon_s)
        if panel.is_empty() or self.label not in panel:
            raise ValueError(f"empty daily panel or missing label {self.label}")
        if self.label in {*allowed_columns, *library_factors}:
            raise ValueError("daily_cs label cannot be a feature or library factor")
        _check_unique(panel)
        panel = panel.sort("instrument", "date")
        self.allowed_columns = frozenset(allowed_columns)
        self.library_factors = tuple(library_factors)
        self.data = {}
        for col in {*allowed_columns, *library_factors, self.label}:
            arr = panel[col].cast(pl.Float64).to_numpy()
            self.data[col] = np.where(np.isfinite(arr), arr, np.nan)
        self.base_good = ((panel["flags"].cast(pl.Int64).fill_null(1).to_numpy() & 0b1011) == 0
                          if "flags" in panel else np.ones(panel.height, dtype=bool))
        dates = panel["date"].to_numpy()
        calendar, codes = np.unique(dates, return_inverse=True)
        self.eval_dates = tuple(sorted(set(eval_dates))) if eval_dates is not None else tuple(calendar)
        self.in_eval = np.isin(dates, self.eval_dates)
        self.good = self.base_good & self.in_eval
        self.data[self.label] = np.where(self.in_eval, self.data[self.label], np.nan)
        lengths = panel.group_by("instrument", maintain_order=True).len()["len"].to_numpy()
        ends = np.cumsum(lengths, dtype=np.int64)
        self.groups = [slice(end - int(n), end) for end, n in zip(ends, lengths)]
        self.prev_row = np.full(panel.height, -1, dtype=np.int64)
        for group in self.groups:
            rows = np.arange(group.start + 1, group.stop)
            rows = rows[(np.diff(codes[group]) == 1) & self.base_good[rows - 1]]
            self.prev_row[rows] = rows - 1
        self.min_cs_size = min_cs_size
        self.cs_groups = [idx for day in self.eval_dates if len(idx := np.flatnonzero(dates == day)) >= min_cs_size]
        self.corr_rows = _sample(np.flatnonzero(self.good), 50000)
        self.extra_library_arrays = {}
        for name, values in (extra_library_arrays or {}).items():
            arr = np.asarray(values, dtype=float)
            if arr.shape != (panel.height,):
                raise ValueError(f"library factor {name} must have shape ({panel.height},)")
            self.extra_library_arrays[name] = np.where(np.isfinite(arr), arr, np.nan)
        columns = [_unit_vector(v[self.corr_rows]) for v in self._library_vectors()]
        columns = [v for v in columns if v is not None]
        self.library_basis = np.empty((len(self.corr_rows), 0))
        if columns:
            u, s, _ = np.linalg.svd(np.column_stack(columns), full_matrices=False)
            self.library_basis = u[:, s > 1e-6 * s[0]]
        self.memo = OrderedDict()
        self.capacity = max(1, min(512, (128 << 20) // (8 * panel.height)))

    def _correlations(self, values, lag=False):
        label = self.data[self.label]
        correlations = []
        for rows in self.cs_groups:
            rows = rows[self.good[rows]]
            if lag:
                rows = rows[self.prev_row[rows] >= 0]
            x = values[self.prev_row[rows] if lag else rows]
            y = label[rows]
            if np.count_nonzero(np.isfinite(x) & np.isfinite(y)) >= self.min_cs_size:
                ic = spearman(x, y)
                if np.isfinite(ic):
                    correlations.append(ic)
        return np.asarray(correlations)

    def ic_metrics(self, node):
        ics = self._correlations(self.evaluate(node))
        mean = ics.mean() if ics.size else np.nan
        std = ics.std(ddof=1) if ics.size > 1 else 0
        return dict(mean_ic=mean, icir=mean / std if std else np.nan,
                    day_sign_winrate=np.mean(np.sign(ics) == np.sign(mean)) if ics.size else 0., n_obs=ics.size)

    def lag1_retention(self, values, base_ic):
        if not np.isfinite(base_ic) or not base_ic:
            return 0.
        ics = self._correlations(values, lag=True)
        return float(np.clip(ics.mean() / base_ic, 0, 1)) if ics.size else 0.


def select_daily_cs_subset(panel_cache: DailyCSPanel, max_train_rows: int):
    """Python half-open instrument slices, Julia one-based inclusive CS indices (zero missing predecessor)."""
    if max_train_rows < 1:
        raise ValueError("expected a positive training row budget")
    groups = panel_cache.groups
    n = len(panel_cache.good)
    if n > max_train_rows:
        k = min(len(groups), max(panel_cache.min_cs_size, int(max_train_rows * len(groups) / n)))
        groups = [groups[i] for i in np.linspace(0, len(groups) - 1, k, dtype=int)]
    rows = np.concatenate([np.arange(g.start, g.stop) for g in groups])
    ends = np.cumsum([g.stop - g.start for g in groups])
    packed = np.zeros(n + 1, dtype=np.int64)
    packed[rows] = np.arange(1, len(rows) + 1)
    dates = []
    for idx in panel_cache.cs_groups:
        selected = packed[idx]
        selected = selected[selected > 0]
        if len(selected) >= panel_cache.min_cs_size:
            dates.append(selected)
    cs_ends = np.cumsum([len(d) for d in dates], dtype=np.int64)
    cs_rows = np.concatenate(dates) if dates else np.empty(0, dtype=np.int64)
    return (rows, np.r_[0, ends[:-1]], ends, cs_rows, np.r_[0, cs_ends][:-1] + 1,
            cs_ends, packed[panel_cache.prev_row[rows]])
