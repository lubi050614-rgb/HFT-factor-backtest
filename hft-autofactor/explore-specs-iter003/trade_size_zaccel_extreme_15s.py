"""Explore-lane prototype spec (iter-003 R8, family R8A).

trade_size_zaccel_extreme_15s: extremity-weighted z-ACCELERATION on the
granularity regime (log average trade size). The 15s acceleration (2nd
difference) of z_300(log avg_trade_size_60s) weighted by |z|: curvature of
the retail-dust <-> institutional-ticket composition switch.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _log_size() -> pl.Expr:
    """log(avg_trade_size_60s); null when size <= 0 (no-fill rows)."""
    x = pl.col("avg_trade_size_60s")
    return pl.when(x > 0.0).then(x.log()).otherwise(pl.lit(None, dtype=pl.Float64))


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z * |z| where d2z = 15s acceleration of the size-regime z.

    Warm-up rows null (z warm-up propagates through two shifts).
    """
    z = _z(_log_size(), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    return part.select((d2z * z.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="trade_size_zaccel_extreme_15s",
    mechanism=(
        "Granularity-regime curvature: the 15s z-acceleration of z_300 "
        "(log avg_trade_size_60s), weighted by the extremity |z| of the "
        "size regime. avg_trade_size_60s measures the mean per-trade "
        "volume over the trailing minute -- the composition of "
        "participation (small prints = retail/algo dust, large prints = "
        "institutional tickets). Round-2 established that size LEVELS "
        "and 60s momentum are dead (0/6): asking 'are tickets big?' has "
        "no incremental information. The ACCELERATION asks a different "
        "question: is the tape actively SWITCHING granularity at "
        "increasing speed? When the size regime is already stretched "
        "(high |z|: tickets unusually large vs the 300s norm) and the "
        "curvature is positive, the switch into institutional "
        "granularity is INTENSIFYING -- big tickets arriving ever "
        "faster-relative, the footprint of an execution program ramping "
        "into the book, whose directional impact continues. Negative "
        "curvature at stretched-small regimes marks accelerating "
        "granularity collapse (liquidity thinning to dust). The |z| "
        "weight suppresses routine composition fluctuation. Derivative "
        "form on a size base is the gap left by round-2's level/mom "
        "deaths: the template family validated on book/imbalance and "
        "gap bases, applied to the granularity substrate in its only "
        "untested (acceleration) derivative."
    ),
    info_set="avg_trade_size_60s (wishlist batch-1)",
    inspiration=(
        "iter-003 R8A family brief direction 2: size regime via z/"
        "extreme dynamics. Round-2 killed size LEVEL/momentum (0/6); "
        "the extremity-weighted z-acceleration form is the untested "
        "derivative on the granularity base."
    ),
    compute=compute,
)
