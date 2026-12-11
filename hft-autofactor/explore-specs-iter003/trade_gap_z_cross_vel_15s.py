"""Explore-lane prototype spec (iter-003 R8, family R8A).

trade_gap_z_cross_vel_15s: z-level vs instantaneous-velocity divergence on
the inter-trade gap, CROSSING form -- the 300s z of log1p(trade_gap_ms)
crossed zero within the last 15s; value is the z-velocity, only at
crossings, else 0. Tape-state regime-flip events (quiet <-> busy norm).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s crossing lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(z_now - z_15s_ago) where sign(z) flipped over 15s, else 0.

    Warm-up rows null; non-crossing rows exactly 0; crossing rows carry
    the signed velocity of the tape-state regime flip.
    """
    z = _z(pl.col("trade_gap_ms").log1p(), W)
    z_lag = z.shift(LAG)
    flip = (
        pl.when(z.is_null() | z_lag.is_null())
        .then(pl.lit(None, dtype=pl.Float64))
        .when((z.sign() != z_lag.sign()) & (z != 0) & (z_lag != 0))
        .then(1.0)
        .otherwise(0.0)
    )
    return part.select((flip * (z - z_lag)).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="trade_gap_z_cross_vel_15s",
    mechanism=(
        "Tape-state regime-flip events: the trailing-300s z of log1p "
        "trade_gap_ms crosses zero within 15s. A positive z means the "
        "tape has been quieter than its 300s norm (liquidity vacuum "
        "regime), negative means busier (active-execution regime). A "
        "zero-crossing of this z is the EVENT at which the market "
        "switches from one tape state to the other: quiet-to-busy "
        "crossings mark the arrival of execution flow into a depleted "
        "book -- the first prints after a vacuum carry outsized "
        "information and price impact; busy-to-quiet crossings mark "
        "sudden participation withdrawal -- liquidity providers stepping "
        "back ahead of information, the quiet-before-the-move signature. "
        "The crossing VELOCITY scores how decisive the flip is: a fast, "
        "forceful cross is an abrupt collective regime change (high "
        "conviction), a slow drift across zero is indecisive churn. "
        "Event-sparse (0 off crossings), so the factor concentrates all "
        "weight on the transition moments where conditional return "
        "distributions shift most. Economically distinct from "
        "gap_x_direction (round-1 dead: level of quietness x concurrent "
        "TI sign): this is the zero-crossing EVENT of the smoothed tape-"
        "state z, not a level interaction -- same construction family as "
        "the round-4-admitted ofi_z_cross_vel_15s cluster, applied to "
        "the untested time-domain silence base."
    ),
    info_set="trade_gap_ms (wishlist batch-1)",
    inspiration=(
        "iter-003 R8A family brief direction 3: trade_gap_ms dynamics via "
        "the crossing template -- the z-cross-vel event detector applied "
        "to tape silence (liquidity-vacuum regime flips)."
    ),
    compute=compute,
)
