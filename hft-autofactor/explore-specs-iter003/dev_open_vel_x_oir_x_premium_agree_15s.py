"""Explore-lane prototype spec (iter-003 R11, family R11D).

dev_open_vel_x_oir_x_premium_agree_15s: book-supported open-anchor stretch
velocity WITH the premium drift -- the agree twin testing whether the
contrarian (div) half dominates the anchor x premium surface.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
LAG30 = 10  # 10 x 3s rows = 30s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """v30 * |zo| * |zp| * 1[oir agrees] * 1[premium vel agrees]; null warm-up."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v30 = dev.diff(LAG30)
    zo = _z(pl.col("oir"), W)
    zv = _z(pl.col("iopv_velocity"), W)
    zp = _z(pl.col("iopv_premium"), W)
    oir_agree = (v30.sign() == zo.sign()).cast(pl.Float64)
    prem_agree = (v30.sign() == zv.sign()).cast(pl.Float64)
    return part.select(
        (v30 * zo.abs() * zp.abs() * oir_agree * prem_agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_x_oir_x_premium_agree_15s",
    mechanism=(
        "Premium-supported open-anchor stretch: the 30s velocity of "
        "deviation from the opening consensus (bps), weighted by "
        "|z_300(oir)| x |z_300(iopv_premium)|, emitted only when the slow "
        "book regime z_300(oir) AND z_300(iopv_velocity) both lean WITH the "
        "stretch. Agree twin of the div cell: a stretch accompanied by "
        "premium motion in the same direction is fundamentally accompanied "
        "movement -- the IOPV gap validates the displacement rather than "
        "queueing AP closure against it -- so continuation in the stretch "
        "direction is the predicted outcome. Together the pair tests whether "
        "the contrarian (div) half is the dominant half of the anchor x "
        "premium surface, as it was for fbi_lead x premium in round 10. "
        "Value carries the stretch velocity sign; predicted POSITIVE RankIC "
        "at 15-300s. Opposed-premium rows are exactly zero."
    ),
    info_set="mid_px, open_px, oir, iopv_velocity, iopv_premium",
    inspiration=(
        "iter-003 R11D family brief recipe 1: agree twin of the "
        "contrarian-premium port onto the dev-from-open anchor, testing "
        "whether the negative div half dominates as it did in round 10."
    ),
    compute=compute,
)
