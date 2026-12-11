"""Explore-lane prototype spec (iter-003 R8, family R8A).

arrival_size_x_zvel_15s: cross-column VELOCITY AGREEMENT between trade
arrival rate and average trade size. The 15s z-velocity of z_300(n_trades)
amplified by the 15s z-velocity magnitude of z_300(log avg_trade_size),
ONLY when both velocities share sign; zero on disagreement. Rising arrival
AND rising size = institutional footprint; joint retreat = withdrawal.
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
    """dz_arrival * |dz_size| when signs agree; 0 on disagreement.

    Warm-up rows null (nulls propagate through the sign comparison).
    """
    za = _z(pl.col("n_trades_60s"), W)
    zs = _z(_log_size(), W)
    dza = za - za.shift(LAG)
    dzs = zs - zs.shift(LAG)
    agree = (dza.sign() == dzs.sign()).cast(pl.Float64)
    return part.select((dza * dzs.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="arrival_size_x_zvel_15s",
    mechanism=(
        "Institutional footprint construction/deconstruction: the 15s "
        "z-velocity of the trade-arrival regime (z_300 n_trades_60s) "
        "amplified by the 15s z-velocity magnitude of the size regime "
        "(z_300 log avg_trade_size_60s), emitted ONLY when both "
        "velocities move the same way. Retail noise and HFT churn move "
        "count and size in OPPOSITE directions (more prints, smaller "
        "tickets; or thinning tape, bigger tickets). Only genuine "
        "institutional execution moves BOTH together: a slicing program "
        "ramping up emits more prints AND bigger average tickets as it "
        "walks deeper into levels (both z-velocities positive -- "
        "footprint expanding), while program completion or withdrawal "
        "retreats on both (both negative -- footprint contracting). "
        "The agreement gate isolates exactly these joint-motion rows "
        "and zeros the offsetting ones; the sign carries expansion (+) "
        "vs contraction (-). Neither leg alone is tradable on 588000 "
        "(round-2 killed arrival/size levels and round-6 killed n_"
        "trades velocity as single substrates: 'trade count is not "
        "informed flow'); the JOINT velocity agreement is the new "
        "economic input -- it is the cross-column differential that "
        "separates institutional ramps from churn. ts_agree-style gate, "
        "applied across COLUMNS instead of timescales."
    ),
    info_set="n_trades_60s, avg_trade_size_60s (wishlist batch-1)",
    inspiration=(
        "iter-003 R8A family brief direction 2: arrival-x-size "
        "interaction (rising arrival AND rising size = institutional "
        "footprint). Both single substrates are dead alone (rounds 2/6); "
        "the agreement-gated joint velocity is untested."
    ),
    compute=compute,
)
