"""Explore-lane prototype spec (iter-003 R10, family R10B).

oir_lead_extreme_1p5sig: the reversed lead (touch leading deep) emitted
only in the 1.5sigma extreme regime; value carries the reversed-lead sign,
sub-threshold rows exactly zero.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback
LEAD = 5     # 5 x 3s rows = 15s lead/lag
THRESH = 1.5


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid - total_ask)/(total_bid + total_ask); null on empty book."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """rev * 1[|rev| >= 1.5]; two-sided gate; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo_lag = (zo - zo.shift(VEL)).shift(LEAD)  # touch z-velocity 15s ago
    vf = zf - zf.shift(VEL)                    # deep z-velocity now
    rev = _z(vo_lag - vf, W)                   # reversed lead gap
    gate = (rev.abs() >= THRESH).cast(pl.Float64)
    return part.select((rev * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_lead_extreme_1p5sig",
    mechanism=(
        "Only the loudest touch-led episodes: the admitted reversed-lead "
        "factor (oir_lead_fbi_zvel_diff_15s, -0.0495, five horizons, "
        "the most orthogonal admitted factor) restricted to rows where "
        "its magnitude exceeds 1.5sigma, two-sided; sub-threshold rows "
        "exactly zero. Cross-level temporal order is noisy near the "
        "middle of its distribution, where a small reversed gap can be "
        "ordinary quote churn; the extremes are unmistakable touch-led "
        "events -- either aggressive consumption pulling the deep book "
        "along (positive extreme) or a touch that ran far ahead of a "
        "quiet deep side (negative extreme, snap-back risk). Rounds 6-7 "
        "established the 1.5sigma two-sided threshold as live (3sigma "
        "too sparse), and its deep-lead twin fbi_lead_extreme_1p5sig_15s "
        "was admitted; this ports the concentration to the reversed "
        "direction, predicted to preserve the parent's negative RankIC "
        "with stronger per-row conviction."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10B family brief: 1.5sigma extreme regime on the "
        "reversed lead; threshold from rounds 6-7."
    ),
    compute=compute,
)
