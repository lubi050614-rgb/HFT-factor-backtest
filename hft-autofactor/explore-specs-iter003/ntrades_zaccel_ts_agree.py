"""Explore-lane prototype spec (iter-003 R8, family R8A).

ntrades_zaccel_ts_agree: timescale CONFIRMATION gate on the trade-arrival
rate z-acceleration. Fast 15s z-acceleration of z_300(n_trades_60s)
amplified by the slow 60s z-acceleration magnitude, ONLY when both
accelerations share sign; zero on disagreement. The definitive test of the
arrival substrate under the strictest (consensus) gate.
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
    z = _z(pl.col("n_trades_60s"), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    d2z15 = dz15 - dz15.shift(LAG15)
    d2z60 = dz60 - dz60.shift(LAG60)
    agree = (d2z15.sign() == d2z60.sign()).cast(pl.Float64)
    return part.select((d2z15 * d2z60.abs() * z.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ntrades_zaccel_ts_agree",
    mechanism=(
        "Timescale-confirmation acceleration on trade intensity: the fast "
        "15s z-acceleration of z_300(n_trades_60s), amplified by the "
        "slow 60s z-acceleration magnitude, emitted ONLY when both "
        "accelerations share sign. n_trades_60s counts executions in "
        "the trailing minute -- the direct trading-intensity gauge. "
        "Consensus curvature of the intensity regime marks information "
        "episodes confirmed at both cadences: trade count ramping at "
        "increasing speed on the 15s scale while the 60s curvature "
        "agrees is a Hawkes-style self-excited burst with multi-horizon "
        "commitment (both the fastest execution flow and the minute-"
        "scale participation trend igniting together), the onset of an "
        "information episode that unfolds over 15s-15min. Disagreement "
        "rows are exactly zero. Evidence status is honest: round-6 "
        "found n_trades velocity/acceleration single-scale forms IS-dead "
        "('trade count is not informed flow on 588000'); but the "
        "consensus gate is the ONLY derivative form never tested on "
        "this substrate, and it is strictly sparser (round-6's dead "
        "forms were extremity-weighted or disagreement-carrying "
        "products, not confirmation-only). If the consensus gate also "
        "fails here, the arrival-rate substrate is closed for all "
        "derivative templates; if it passes, the selectivity of the "
        "gate -- not the substrate -- was the missing ingredient."
    ),
    info_set="n_trades_60s (wishlist batch-1)",
    inspiration=(
        "iter-003 R8A family brief direction 1: arrival dynamics via the "
        "timescale-confirmation template -- the one untested form on the "
        "arrival substrate, whose single-scale derivatives died in "
        "round-6."
    ),
    compute=compute,
)
