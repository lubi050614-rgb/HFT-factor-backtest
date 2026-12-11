"""Explore-lane prototype spec (iter-003 R7, family R7B).

oir_vel15_accel60_div_15s: cross-window exhaustion -- FAST velocity over SLOW
acceleration dominance ratio on the top-of-book imbalance. z(15s z-velocity)
divided by (1 + |z(60s z-acceleration)|): fires when the fast edge is moving
extremely but the slow (60s) acceleration fuel has faded -- multi-timescale
exhaustion where the fast thrust lacks backing from the slow curvature.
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


def compute(part: pl.DataFrame) -> pl.Series:
    """z(dz_15) / (1 + |z(d2z_60)|): fast velocity over faded slow accel.

    dz_15 = z - z.shift(5)  (15s velocity)
    dz_60 = z - z.shift(20) (60s velocity)
    d2z_60 = dz_60 - dz_60.shift(20)  (60s acceleration)

    Denominator >= 1.0 so the ratio is bounded; maximal when fast velocity z
    is extreme while slow acceleration z is near zero. Warm-up rows null.
    """
    z_e = _z(pl.col("oir"), W)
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
    name="oir_vel15_accel60_div_15s",
    mechanism=(
        "Fast-edge exhaustion without slow-regime backing: the z of the "
        "15s z-velocity of oir divided by (1 + |z of its 60s "
        "z-acceleration|). The fast (15s) velocity measures the "
        "instantaneous touch-rebuild rate; the slow (60s) acceleration "
        "measures whether the broader one-minute pressure regime is still "
        "curving in the same direction. When the fast velocity z is "
        "extreme but the slow acceleration z has faded toward zero "
        "(denominator ~1), the touch is moving fast but the slow "
        "curvature has gone flat -- a fast thrust that the broader "
        "regime is no longer backing. This multi-timescale mismatch "
        "identifies a fast spike unsupported by sustained pressure: the "
        "fast edge will exhaust and revert because the slow fuel is gone. "
        "When the slow acceleration IS still strong (denominator grows), "
        "the fast thrust has full multi-timescale backing -- a "
        "continuation regime -- so the ratio shrinks. Sign carried by the "
        "fast velocity. Distinct from the admitted oir_vel_accel_div_15s "
        "(BOTH velocity and acceleration at 15s: single-timescale "
        "exhaustion; HERE the cross-window mismatch between fast velocity "
        "and slow acceleration is a different economic question -- "
        "multi-timescale fuel disagreement) and from oir_mom_60s (raw "
        "60s delta, no division or cross-window structure)."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7-B family brief: cross-window exhaustion -- fast "
        "15s velocity divided by (1 + |slow 60s acceleration|), testing "
        "whether multi-timescale fuel mismatch carries incremental signal."
    ),
    compute=compute,
)
