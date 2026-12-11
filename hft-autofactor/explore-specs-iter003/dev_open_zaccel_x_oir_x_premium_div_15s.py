"""Explore-lane prototype spec (iter-003 R11, family R11D).

dev_open_zaccel_x_oir_x_premium_div_15s: book-supported curvature of the
open-anchor stretch AGAINST the premium drift -- accelerating unsupported
stretch; zero when premium supports the curvature.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
LAG15 = 5  # 5 x 3s rows = 15s step for velocity and acceleration


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z * |zo| * |zp| * 1[oir agrees] * 1[premium vel opposes]; null warm-up."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    z = _z(dev, W)
    dz = z - z.shift(LAG15)
    d2z = dz - dz.shift(LAG15)
    zo = _z(pl.col("oir"), W)
    zv = _z(pl.col("iopv_velocity"), W)
    zp = _z(pl.col("iopv_premium"), W)
    oir_agree = (d2z.sign() == zo.sign()).cast(pl.Float64)
    prem_div = (d2z.sign() != zv.sign()).cast(pl.Float64)
    return part.select(
        (d2z * zo.abs() * zp.abs() * oir_agree * prem_div).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_zaccel_x_oir_x_premium_div_15s",
    mechanism=(
        "Accelerating unsupported open-anchor stretch: the 15s z-acceleration "
        "(second difference of z_300(deviation-from-open bps)), weighted by "
        "|z_300(oir)| x |z_300(iopv_premium)|, emitted only when the slow "
        "book regime z_300(oir) leans with the curvature while "
        "z_300(iopv_velocity) drifts against it. Curvature that is still "
        "steepening a stretch the premium opposes is over-extension seen at "
        "the derivative level: the pushing side is spending its last fuel "
        "while AP restoration flow queues against the gap, the contrarian "
        "recipe that made every admitted round-10 fbi_lead x premium cell "
        "negative, here applied to the admitted dev_open_zaccel lineage. "
        "Value carries the curvature sign; predicted NEGATIVE RankIC at "
        "15-300s. Premium-supporting rows are exactly zero."
    ),
    info_set="mid_px, open_px, oir, iopv_velocity, iopv_premium",
    inspiration=(
        "iter-003 R11D family brief recipe 1: contrarian-premium port onto "
        "the dev_open_zaccel forms (round-9 admitted z-acceleration anchor "
        "base)."
    ),
    compute=compute,
)
