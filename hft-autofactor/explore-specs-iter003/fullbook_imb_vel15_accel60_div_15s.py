"""Explore-lane prototype spec (iter-003 R7, family R7B).

fullbook_imb_vel15_accel60_div_15s: cross-window exhaustion -- FAST velocity
over SLOW acceleration dominance ratio on the full-book imbalance.
z(15s z-velocity) divided by (1 + |z(60s z-acceleration)|): fires when the
fast broad-book velocity is extreme but the slow 60s acceleration fuel has
faded -- multi-timescale exhaustion of deep-book pressure.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 300s trailing z window
LAG = 5  # 15s lookback for fast velocity
LAG60 = 20  # 60s lookback for slow acceleration


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid_vol - total_ask_vol) / (total_bid_vol + total_ask_vol)."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """z(dz_15) / (1 + |z(d2z_60)|): fast velocity over faded slow accel.

    dz_15 = z - z.shift(5)  (15s velocity)
    dz_60 = z - z.shift(20) (60s velocity)
    d2z_60 = dz_60 - dz60.shift(20)  (60s acceleration)

    Denominator >= 1.0 so the ratio is bounded; maximal when fast velocity z
    is extreme while slow acceleration z is near zero. Warm-up rows null.
    """
    z_e = _z(_fullbook_imb(), W)
    # fast 15s velocity
    dz15_e = z_e - z_e.shift(LAG)
    # slow 60s velocity and its acceleration
    dz60_e = z_e - z_e.shift(LAG60)
    d2z60_e = dz60_e - dz60_e.shift(LAG60)
    tmp = part.select(
        dz15_e.alias("_dz15"), d2z60_e.alias("_d2z60")
    )
    tmp = tmp.select(
        _z(pl.col("_dz15"), W).alias("_zdz15"),
        _z(pl.col("_d2z60"), W).alias("_zd2z60"),
    )
    return tmp.select(
        (pl.col("_zdz15") / (1.0 + pl.col("_zd2z60").abs())).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fullbook_imb_vel15_accel60_div_15s",
    mechanism=(
        "Fast broad-book exhaustion without slow-regime backing: the z of "
        "the 15s z-velocity of the full-book imbalance divided by "
        "(1 + |z of its 60s z-acceleration|). The full-book imbalance "
        "sums the ENTIRE visible book; its fast (15s) velocity measures "
        "the instantaneous broad-pressure change rate, while its slow "
        "(60s) acceleration measures whether the one-minute deep-book "
        "pressure regime is still curving. When the fast velocity z is "
        "extreme but the slow acceleration z has faded toward zero "
        "(denominator ~1), the whole-book pressure is spiking fast but "
        "the slow regime has gone flat -- a broad thrust that the "
        "patient-order layer is no longer backing. Deep-book pressure "
        "builds through large institutional orders; a fast velocity spike "
        "without slow acceleration means the institutions have stopped "
        "reposting -- the spike is a transient liquidity event, not a "
        "sustained shift, and will exhaust. When the slow acceleration IS "
        "still strong (denominator grows), the fast thrust has multi-"
        "timescale institutional backing -- continuation -- so the ratio "
        "shrinks. Sign carried by fast velocity. Distinct from "
        "oir_vel15_accel60_div_15s (different base: oir is touch tilt, "
        "fullbook is whole-book pressure with different slow-regime "
        "dynamics) and from the admitted fullbook_imb_vel_accel_div_15s "
        "(BOTH velocity and acceleration at 15s: single-timescale; HERE "
        "the cross-window fast-vs-slow mismatch is a different question)."
    ),
    info_set="total_bid_vol, total_ask_vol (batch-2)",
    inspiration=(
        "iter-003 R7-B family brief: cross-window exhaustion on the "
        "full-book imbalance; deep-book multi-timescale fuel mismatch."
    ),
    compute=compute,
)
