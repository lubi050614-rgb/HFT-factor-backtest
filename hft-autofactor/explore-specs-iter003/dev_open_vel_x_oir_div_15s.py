"""Explore-lane prototype spec (iter-003 R9, family R9D).

dev_open_vel_x_oir_div_15s: the CONFLICT cell on the open anchor: 30s
velocity of deviation-from-open (bps) weighted by |z_300(oir)|, emitted ONLY
when the two signs DISAGREE (stretch widening against the touch regime),
exactly zero on agreement. Divergence partition twin of
dev_open_vel_x_oir_agree_15s.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG30 = 10  # 10 x 3s rows = 30s velocity
W = 100     # 100 x 3s rows = 300s trailing z window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """v30(dev) * |z_oir| * (sign(v30) != sign(z_oir)); warm-up null."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v30 = dev.diff(LAG30)
    zg = _z(pl.col("oir"), W)
    div = (v30.sign() != zg.sign()).cast(pl.Float64)
    return part.select((v30 * zg.abs() * div).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_x_oir_div_15s",
    mechanism=(
        "Unsupported open-anchor stretch -- deviation widening AGAINST the "
        "touch regime: the 30s velocity of deviation-from-open (bps) "
        "weighted by |z_300(oir)|, emitted only when the signs disagree. A "
        "stretch from the open still widening while the book regime has "
        "been rebuilding the OPPOSITE way has no quote-side fuel: the "
        "displacement is either stale-anchor drift or exhaustion of the "
        "pushing side, and market makers positioned against it are set to "
        "fade. Open-anchored reversion (benchmark quoting pull and ETF "
        "creation/redemption restoring the opening consensus) therefore "
        "dominates, implying a NEGATIVE RankIC of the value's own sign at "
        "15-60s. Agreement rows are exactly zero -- they are the "
        "continuation cell scored by dev_open_vel_x_oir_agree_15s; the two "
        "specs partition the sample into disjoint row sets with opposite "
        "economics, mirroring the round-8 premium agree/div construction."
    ),
    info_set="mid_px, open_px, oir",
    inspiration=(
        "iter-003 R9D family brief direction 8: conflict cell on the twin "
        "anchor; round-8 premium agree/div pair and the round-8 champion "
        "agree gate motivate the partition."
    ),
    compute=compute,
)
