"""Explore-lane prototype spec (iter-003 R10, family R10A).

premium_momentum_x_ofi15_agree: fast-flow-gated premium momentum -- the 60s
sign-persistence momentum of z_300(iopv_velocity) emitted only when
z_300(ofi_15s) shares its sign, weighted by the flow extremity. Fast book-
delta flow serves purely as the confirming (second) leg.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
M = 20   # 20 x 3s rows = 60s momentum window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """mom * |z_ofi15| * (sign(mom) == sign(z_ofi15)); warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    mom = (zv * zv.abs()).rolling_mean(window_size=M, min_samples=M)
    zf = _z(pl.col("ofi_15s"), W)
    agree = (mom.sign() == zf.sign()).cast(pl.Float64)
    return part.select((mom * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_momentum_x_ofi15_agree",
    mechanism=(
        "Fast-flow-gated premium momentum: the 60s sign-persistence momentum "
        "of z_300(iopv_velocity) emitted ONLY when z_300(ofi_15s) shares its "
        "sign, weighted by the flow extremity. Round 8 admitted "
        "premium_vel_x_ofi15_agree (the fast book-delta gate on premium "
        "VELOCITY, +0.082 at 15s) and round 9 admitted the oir-gated "
        "MOMENTUM parent; this crosses the two, testing whether the "
        "persistence base tolerates the fast-flow gate the velocity base "
        "tolerated -- with ofi_15s used strictly as the confirming leg, per "
        "the lesson that premium tolerates fast flow only in that role. A "
        "minute of one-way premium drift whose fastest book-delta flow still "
        "points the same way is a program whose execution leg is active "
        "RIGHT NOW (continuation); opposed-flow rows are exactly zero. The "
        "value carries the momentum sign; predicted positive RankIC at "
        "15-300s."
    ),
    info_set="iopv_velocity, ofi_15s",
    inspiration=(
        "iter-003 R10A family brief direction 6: fast-flow confirmatory leg "
        "on the admitted premium momentum base; cross of R8's admitted "
        "premium_vel_x_ofi15_agree gate with R9's admitted momentum form."
    ),
    compute=compute,
)
