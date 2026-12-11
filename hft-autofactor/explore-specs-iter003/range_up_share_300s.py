"""Explore-lane prototype spec (iter-003 R8, family R8C).

range_up_share_300s: upside SHARE of trailing-300s envelope migration --
of all the new-extreme printing over the last 100 rows, the fraction that
extended the day HIGH (vs the day low). Directional breakout-pressure
occupancy, scale-free by construction.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window
EPS = 1e-9  # below this total migration the share is undefined


def _pos_part(x: pl.Expr) -> pl.Expr:
    """Positive part, preserving nulls (row-0 diff is null, not 0)."""
    return (
        pl.when(x.is_null())
        .then(pl.lit(None, dtype=pl.Float64))
        .when(x > 0.0)
        .then(x)
        .otherwise(0.0)
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """sum(d_high+) / (sum(d_high+) + sum(d_low-)) over 100 rows.

    high_px/low_px are the feed's running intraday extremes as of each
    row (causal), so their 1-row diffs are the per-snapshot envelope
    extensions (>= 0 after positive-part clipping against glitches).
    Windows with no envelope migration at all are null; warm-up null.
    """
    d_up = _pos_part(pl.col("high_px").diff(1))
    d_dn = _pos_part(-pl.col("low_px").diff(1))
    up = d_up.rolling_sum(window_size=W, min_samples=W)
    dn = d_dn.rolling_sum(window_size=W, min_samples=W)
    tot = up + dn
    share = (
        pl.when(tot.is_not_null() & (tot > EPS))
        .then(up / tot)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return part.select(share.alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_up_share_300s",
    mechanism=(
        "Directional occupancy of envelope expansion: of all new-extreme "
        "printing over the trailing 300s, the FRACTION that extended the "
        "day high rather than the day low. Every high-side extension is "
        "trades lifting beyond every earlier price (buy-side stop runs, "
        "breakout attempts); every low-side extension is sells pressing "
        "beneath the whole session. The round-2 raw size version of this "
        "idea (net_extreme_drift_600s) died OOS-collapsed, consistent "
        "with the project meta-lesson that RAW magnitudes fail while "
        "RATIO / share forms survive (hidden-depth pos_frac and vis-share "
        "admitted where raw hidden depth died). The share normalizes by "
        "total boundary activity: a quiet trend day printing mostly "
        "high-side extensions and a violent two-sided day with the same "
        "upside bias score equally, isolating DIRECTIONAL conviction from "
        "activity level. Persistent one-sided extreme migration is the "
        "footprint of an informed side working stops, and stop-cascade "
        "mechanics make such migration persist; the bounded [0,1] "
        "occupancy statistic is near-orthogonal to momentum levels (which "
        "measure displacement, not which boundary is doing the moving)."
    ),
    info_set="high_px, low_px",
    inspiration=(
        "iter-003 R8C family brief direction 4 (range expansion, signed "
        "by direction); round-2 death of net_extreme_drift_600s (raw "
        "magnitude) plus the ratio-form meta-lesson (hidden_imb_pos_frac, "
        "div_x_vis_share admitted) motivated the share rewrite; high/low "
        "are the feed's running extremes per the batch-2 wide-table docs "
        "(causality holds)."
    ),
    compute=compute,
)
