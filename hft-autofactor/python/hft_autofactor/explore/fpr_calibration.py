"""Block-label null calibration of the pre-screen's statistical and fee gates."""
from collections.abc import Sequence

import numpy as np
import polars as pl

from ..eval.ic import ic_stats, label_column
from ..eval.splits import purged_day_splits
from .complexity import series_quality_metrics
from .screen import (
    ScreenConfig, _SECONDARY_CHECKS, _daily_clustered_ic_stats, _fit_residuals,
    _primary_gates, _secondary_gates, _t_hurdles,
)


class _LabelBlocks:
    """Index sparse days by instrument and intraday time, never by row ordinal."""

    def __init__(self, panel, dates, labels):
        self.panel = panel.filter(pl.col("date").is_in(dates))
        self.labels = labels
        self.values = self.panel.select(labels).to_numpy().astype(float, copy=False)
        instruments = self.panel["instrument"].to_physical().rank("dense").to_numpy().astype(np.int64)
        self.width = 86_400_000
        self.days = []
        times = self.panel["ts_ms"].to_numpy() % self.width
        keys = instruments * self.width + times
        groups = self.panel.select("date").with_row_index().group_by("date").agg("index")
        date_rows = dict(zip(groups["date"], groups["index"]))
        for date in dates:
            rows = np.asarray(date_rows.get(date, []), dtype=np.intp)
            rows = rows[np.argsort(keys[rows])]
            day_keys = keys[rows]
            if not len(rows) or np.any(np.diff(day_keys) == 0):
                raise ValueError(f"missing date or ambiguous instrument timestamps on {date}")
            ticks, tick_index = np.unique(times[rows], return_inverse=True)
            self.days.append((rows, day_keys, ticks, tick_index))

    def draw(self, rng, scheme):
        count = len(self.days)
        donors = np.arange(count)
        if scheme == "day_derangement":
            if count < 2:
                raise ValueError("day_derangement needs at least two dates in each split")
            while np.any(donors == np.arange(count)):
                donors = rng.permutation(count)
        values = np.full(self.values.shape, np.nan)
        for target, donor in enumerate(donors):
            rows, keys, ticks, tick_index = self.days[target]
            source_rows, source_keys, _, _ = self.days[donor]
            sign = 1
            if scheme == "circular_rademacher":
                offset = rng.integers(1, len(ticks)) if len(ticks) > 1 else 0
                keys = keys - ticks[tick_index] + ticks[(tick_index + offset) % len(ticks)]
                sign = rng.choice((-1, 1))
            lookup = np.searchsorted(source_keys, keys).clip(max=len(source_keys) - 1)
            matched = source_keys[lookup] == keys
            values[rows[matched]] = sign * self.values[source_rows[lookup[matched]]]
        return self.panel.with_columns(pl.Series(label, values[:, idx])
                                       for idx, label in enumerate(self.labels))


def _rank_ics(panel, factor, label):
    return (panel.filter(pl.col(factor).is_finite() & pl.col(label).is_finite())
            .group_by("date", "instrument", maintain_order=True)
            .agg(pl.corr(factor, label, method="spearman").alias("ic")))


def calibrate_screen_fpr(
    panel: pl.DataFrame, factor_col: str, dates: Sequence[str], *,
    horizons: Sequence[int] = (15, 30, 60, 300, 900), screen_cfg: ScreenConfig | None = None,
    n_trials_seed: int = 100, dev_touches_seed: int = 1, n_perms: int = 100,
    scheme: str = "day_derangement", max_acceptable_fpr: float = 0.05, seed: int = 42,
) -> dict:
    """Estimate P(any horizon passes), conditional on the supplied factor and counts.

    Seeds are effective ledger/audit counts, held fixed across null replicates.
    The single-test diagnostic counts individual (draw, horizon) tests. IS and OOS
    are permuted separately; holdout and embargo dates cannot donate labels.
    This panel-only test does not audit prototype source or library duplication.
    """
    if scheme not in ("day_derangement", "circular_rademacher"):
        raise ValueError(f"unknown null scheme: {scheme}")
    if n_perms < 1 or not 0 <= max_acceptable_fpr <= 1:
        raise ValueError("expected positive n_perms and max_acceptable_fpr in [0, 1]")
    sc = screen_cfg or ScreenConfig()
    dev_dates = sorted(set(dates))
    if sc.holdout_days > 0:
        dev_dates = dev_dates[:-sc.holdout_days]
    splits = purged_day_splits(dev_dates, n_test_days=min(sc.n_test_days, max(1, len(dev_dates) - 2)),
                               mode="anchored", embargo_days=sc.embargo_days)
    effective = [horizon for horizon in dict.fromkeys(horizons) if label_column(horizon) in panel.columns]
    if not splits or not effective:
        raise ValueError("calibration requires a purged development split and available labels")
    labels = [label_column(horizon) for horizon in effective]
    quality = series_quality_metrics(panel.filter(pl.col("date").is_in(dev_dates)).select(factor_col), factor_col)
    quality_ok = ((sc.min_finite_frac is None or quality["finite_frac"] >= sc.min_finite_frac)
                  and (sc.min_active_frac is None or quality["active_frac"] >= sc.min_active_frac)
                  and (sc.max_top1_var_share is None or quality["top1_var_share"] <= sc.max_top1_var_share))
    columns = ["date", "instrument", "ts_ms", factor_col, *labels,
               *(col for col in sc.resid_basis_factors if col in panel.columns)]
    panel = panel.select(list(dict.fromkeys(columns)))
    split = splits[-1]
    train = _LabelBlocks(panel, split.train_dates, labels)
    test = _LabelBlocks(panel, split.test_dates, labels)
    is_lag = min(sc.ic_nw_max_lag, len(split.train_dates) // 3)
    oos_lag = min(sc.ic_nw_max_lag, len(split.test_dates) // 3)
    hurdles = _t_hurdles(sc, max(2, n_trials_seed), max(1, dev_touches_seed), len(effective))
    rng = np.random.default_rng(seed)
    false_positives = single_hits = 0
    for _ in range(n_perms):
        is_panel, oos_panel = train.draw(rng, scheme), test.draw(rng, scheme)
        passed = False
        residual_fit = None
        for horizon, label in zip(effective, labels):
            oos_series = _rank_ics(oos_panel, factor_col, label)
            oos_st = ic_stats(oos_series, factor_col, horizon, max_lag=oos_lag)
            oos_t = (_daily_clustered_ic_stats(oos_series, factor_col, horizon, max_lag=oos_lag)
                     if sc.cluster_t_by_date else oos_st).t_stat_nw
            single_hits += int(np.isfinite(oos_t) and abs(oos_t) >= 2)
            if not quality_ok or passed or not np.isfinite(oos_t) or abs(oos_t) < hurdles[1]:
                continue
            is_series = _rank_ics(is_panel, factor_col, label)
            is_st = ic_stats(is_series, factor_col, horizon, max_lag=is_lag)
            is_t = (_daily_clustered_ic_stats(is_series, factor_col, horizon, max_lag=is_lag)
                    if sc.cluster_t_by_date else is_st).t_stat_nw
            if not all(_primary_gates(sc, is_st, oos_st, is_t, oos_t, *hurdles).values()):
                continue
            if residual_fit is None:
                residual_fit = _fit_residuals(is_panel, oos_panel, factor_col, sc.resid_basis_factors)
                lagged = oos_panel.sort("date", "instrument", "ts_ms").with_columns(
                    pl.col(factor_col).shift(1).over("date", "instrument"))
            secondary = _secondary_gates(sc, factor_col, horizon, oos_panel, lagged, residual_fit,
                                         is_lag, oos_lag, is_st.mean_ic, oos_st.mean_ic, oos_series)
            passed = all(secondary[key] for key in _SECONDARY_CHECKS)
        false_positives += int(passed)
    rate = false_positives / n_perms
    return dict(scheme=scheme, n_perms=n_perms, n_false_positives=false_positives, empirical_fpr=rate,
                max_acceptable_fpr=max_acceptable_fpr, passed_calibration=rate <= max_acceptable_fpr,
                single_test_oos_t_ge_2_rate=single_hits / (n_perms * len(effective)),
                effective_is_t_hurdle=hurdles[0], effective_oos_t_hurdle=hurdles[1],
                cluster_t_by_date=sc.cluster_t_by_date)
