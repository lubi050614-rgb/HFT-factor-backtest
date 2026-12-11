"""Explore-lane prototype spec (iter-003 R8, family R8A).

ltns_zaccel_ts_agree: timescale CONFIRMATION gate on the signed large-trade
footprint z-acceleration. Fast 15s z-acceleration of
z_300(large_trade_net_share_60s) amplified by the slow 60s z-acceleration
magnitude, ONLY when both accelerations share sign; zero on disagreement.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100
LAG15 = 5
LAG60 = 20


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z15 * |d2z60| * |z| when signs agree; 0 when they disagree.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    z = _z(pl.col("large_trade_net_share_60s"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    d2z15 = dz15 - dz15.shift(LAG15)
    d2z60 = dz60 - dz60.shift(LAG60)
    agree = (d2z15.sign() == d2z60.sign()).cast(pl.Float64)
    return part.select((d2z15 * d2z60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ltns_zaccel_ts_agree",
    mechanism=(
        "Timescale-confirmation acceleration on the institutional "
        "footprint: the fast 15s z-acceleration of z_300(large_trade_"
        "net_share_60s), amplified by the slow 60s z-acceleration "
        "magnitude, emitted ONLY when both accelerations point the same "
        "direction. ltns carries the SIGNED net share of the largest "
        "~10% of prints -- the whale footprint (positive = big tickets "
        "net buying, negative = net selling). Its z-acceleration "
        "isolates INTENSIFYING institutional execution tempo. When BOTH "
        "the 15s and the 60s curvature confirm the same direction, the "
        "program is ramping at every horizon: child-order slices are "
        "arriving faster AND the minute-scale execution trend agrees -- "
        "a committed VWAP/TWAP/implementation-shortfall program in its "
        "active phase, whose signed direction continues at 15-60s until "
        "completion. The |z| weight confines firing to whale regimes "
        "already stretched beyond the 300s norm. Disagreement rows are "
        "exactly zero: conflicting curvature across timescales means "
        "inconsistent child-order tempo, i.e. noise. Distinct from the "
        "round-6-admitted ltns_zaccel_extreme_15s (extremity-weighted "
        "single-scale acceleration, 900s-only signal): the ts_agree gate "
        "was the round-6/7 winner precisely because consensus-across-"
        "timescales is sparser and higher-confidence than single-scale "
        "extremity; this spec asks whether the multi-horizon consensus "
        "also sharpens the institutional-footprint signal, and at which "
        "horizons."
    ),
    info_set="large_trade_net_share_60s (batch-2)",
    inspiration=(
        "iter-003 R8A family brief direction 2: size/informed-flow regime "
        "via the timescale-confirmation template -- extending the "
        "round-6-admitted ltns_zaccel_extreme_15s with the round-6/7 "
        "winning ts_agree gate."
    ),
    compute=compute,
)
