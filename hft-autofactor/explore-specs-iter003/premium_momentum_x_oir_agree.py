"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_momentum_x_oir_agree: BOOK-BACKED premium momentum -- the 60s
sign-persistence momentum of z_300(iopv_velocity) gated by sign agreement
with the concurrent z_300(oir) and weighted by its magnitude. Zero when the
book opposes the momentum.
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
    """mom * |z_oir| * (sign(mom) == sign(z_oir)); warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    mom = (zv * zv.abs()).rolling_mean(window_size=M, min_samples=M)
    zg = _z(pl.col("oir"), W)
    agree = (mom.sign() == zg.sign()).cast(pl.Float64)
    return part.select((mom * zg.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_momentum_x_oir_agree",
    mechanism=(
        "Book-backed premium momentum: the 60s sign-persistence momentum "
        "of z_300(iopv_velocity) (mean of signed |z|-weighted velocity), "
        "emitted ONLY when its sign agrees with the concurrent "
        "z_300(oir), and scaled by |z_300(oir)|. A premium that has "
        "drifted one way for a full minute has a program behind it; a "
        "book state that is SIMULTANEOUSLY leaning the same way means "
        "the program's flow environment is still supportive right now, "
        "so the drift continues rather than being absorbed by AP "
        "closure. Momentum rows against the book are exactly zero "
        "(opposed momentum belongs to the divergence family). This "
        "combines the two R9A layers -- trailing velocity persistence "
        "and instantaneous flow confirmation -- so it should fire only "
        "on the highest-conviction continuation setups. Value carries "
        "the momentum sign; predicted continuation at 15-300s, decaying "
        "toward 900s."
    ),
    info_set="iopv_velocity, oir",
    inspiration=(
        "iter-003 R9A family brief direction 14: momentum under the "
        "oir agree gate -- persistence (time) x confirmation (flow) on "
        "the premium regime."
    ),
    compute=compute,
)
