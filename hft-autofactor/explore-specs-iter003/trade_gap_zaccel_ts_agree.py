"""Explore-lane prototype spec (iter-003 R8, family R8A).

trade_gap_zaccel_ts_agree: timescale CONFIRMATION gate on the inter-trade
gap z-acceleration (liquidity-vacuum curvature). Fast 15s z-acceleration of
z_300(log1p trade_gap_ms) amplified by the slow 60s z-acceleration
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
    z = _z(pl.col("trade_gap_ms").log1p(), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    d2z15 = dz15 - dz15.shift(LAG15)
    d2z60 = dz60 - dz60.shift(LAG60)
    agree = (d2z15.sign() == d2z60.sign()).cast(pl.Float64)
    return part.select((d2z15 * d2z60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="trade_gap_zaccel_ts_agree",
    mechanism=(
        "Timescale-confirmation acceleration on tape silence: the fast 15s "
        "z-acceleration of z_300(log1p trade_gap_ms), amplified by the "
        "slow 60s z-acceleration magnitude, emitted ONLY when both "
        "accelerations point the same direction. trade_gap_ms (ms since "
        "the last trade) is the direct tape-silence gauge; its z-"
        "acceleration isolates INTENSIFYING regime transitions of the "
        "tape -- silence building at increasing speed (vacuum deepening) "
        "or silence breaking at increasing speed (execution burst "
        "igniting). When BOTH the 15s and the 60s curvature confirm the "
        "same direction, the transition is multi-horizon: the fastest "
        "liquidity-takers and the minute-scale participation trend are "
        " jointly committing to the same tape-state change, which is the "
        "high-confidence precursor of a directional print -- a deepening "
        "vacuum that both scales agree on precedes an outsized impact "
        "when it resolves, and an agreed-upon burst marks sustained "
        "informed consumption of a thin book. The |z| weight confines "
        "the signal to regimes already stretched versus the 300s norm. "
        "Disagreement rows are exactly zero: conflicting curvature across "
        "timescales is routine tape noise. The ts_agree gate was the "
        "round-6/7 winning form (oir_zaccel_ts_agree t +22.78, the round-"
        "6 strongest); this is its first application to a time-domain "
        "liquidity-vacuum base, which round-5 flagged as a live substrate "
        "family for derivative templates."
    ),
    info_set="trade_gap_ms (wishlist batch-1)",
    inspiration=(
        "iter-003 R8A family brief direction 3: trade_gap_ms dynamics via "
        "the timescale-confirmation template -- the round-6/7 winning "
        "gate applied to the untested tape-silence base."
    ),
    compute=compute,
)
