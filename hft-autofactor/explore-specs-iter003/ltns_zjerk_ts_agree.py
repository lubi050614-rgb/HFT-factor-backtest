"""Explore-lane prototype spec (iter-003 R8, family R8A).

ltns_zjerk_ts_agree: timescale CONFIRMATION gate on the signed large-trade
footprint z-jerk. Fast 15s z-jerk (3rd derivative) of z_300(ltns) amplified
by the slow 60s z-jerk magnitude, ONLY when both jerks share sign; zero on
disagreement. Multi-horizon curvature-break consensus on whale flow.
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
    """d3z15 * |d3z60| * |z| when signs agree; 0 when they disagree.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    z = _z(pl.col("large_trade_net_share_60s"), W)
    # Fast 15s ladder
    dz15 = z - z.shift(LAG15)
    d2z15 = dz15 - dz15.shift(LAG15)
    d3z15 = d2z15 - d2z15.shift(LAG15)
    # Slow 60s ladder
    dz60 = z - z.shift(LAG60)
    d2z60 = dz60 - dz60.shift(LAG60)
    d3z60 = d2z60 - d2z60.shift(LAG60)
    agree = (d3z15.sign() == d3z60.sign()).cast(pl.Float64)
    return part.select((d3z15 * d3z60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ltns_zjerk_ts_agree",
    mechanism=(
        "Timescale-confirmation jerk on the institutional footprint: the "
        "fast 15s z-jerk of z_300(large_trade_net_share_60s), amplified "
        "by the slow 60s z-jerk magnitude, emitted ONLY when both jerks "
        "point the same direction. The jerk (3rd derivative = change of "
        "acceleration) isolates CURVATURE BREAKS -- moments when the "
        "whale program's execution tempo itself abruptly changes "
        "character (a child-order schedule re-timed, an algo switching "
        "between passive and aggressive phases, a program starting or "
        "stopping). When the break is confirmed at BOTH the 15s and 60s "
        "cadences, it is a genuine multi-horizon execution-behavior "
        "change rather than single-print noise: high-confidence inflection "
        "of the signed institutional direction, whose new phase persists "
        "at 15-60s. The |z| weight confines firing to stretched whale "
        "regimes; disagreement rows are exactly zero. Round-7 "
        "established the jerk split: jerk EXTREME products collapse OOS "
        "on every base except oir, but jerk ts_agree LIVES (the oir "
        "version was admitted with panel rho 0.236 -- nearly orthogonal "
        "to everything), so the consensus gate is the only viable jerk "
        "form; this spec ports it to the institutional-footprint base, "
        "where the economic source (execution-schedule inflections) is "
        "independent of the quote-rebuild process that drives oir."
    ),
    info_set="large_trade_net_share_60s (batch-2)",
    inspiration=(
        "iter-003 R8A family brief direction 2: informed-flow regime via "
        "the jerk ts_agree gate -- the round-7 live jerk form (panel-"
        "orthogonal on oir) applied to the whale-footprint base."
    ),
    compute=compute,
)
