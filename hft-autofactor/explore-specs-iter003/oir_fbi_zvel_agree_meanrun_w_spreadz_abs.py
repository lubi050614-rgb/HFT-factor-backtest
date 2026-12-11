"""Explore-lane prototype spec (iter-003 round 15, family R15C).

oir_fbi_zvel_agree_meanrun_w_spreadz_abs: LIQUIDITY-STATE belief weight on
the champion weighted-dur carrier -- the mean length of touch/deep
z-velocity agreement episodes in the trailing 300s, signed by the touch
velocity and weighted by |z_300(quoted_spread_ticks)|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mean run
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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
    """sign(touch vel) x |z_300(spread)| x mean episode length (rows)."""
    zo = _z(pl.col("oir"), W)
    zb = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)   # touch (oir) z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vo.sign() == vb.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((mean_run * vo.sign() * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_agree_meanrun_w_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the champion duration carrier: the "
        "admitted mean length of touch/deep velocity-agreement episodes in "
        "the trailing 300s, signed by the touch velocity, weighted by "
        "|z_300(quoted_spread_ticks)| -- the one live weighting axis "
        "through R3/R4/R13, never yet applied to the oir_fbi coherence "
        "carrier. Coherence episodes formed under an UNUSUAL spread state "
        "carry extra information: an unusually WIDE quote marks stressed, "
        "adverse-selection-prone quoting where keeping both layers "
        "coherent is expensive to maintain, an unusually TIGHT quote marks "
        "competitive urgency to be first; constant-spread windows map to "
        "neutral zero, concentrating the signal in rare-spread episodes. "
        "Predicted positive RankIC at 15-300s; sparsity under the |mean "
        "IC| >= 0.03 floor is the main death channel. Warm-up null, never "
        "zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, quoted_spread_ticks",
    inspiration=(
        "iter-003 R15C brief direction (a): alternative belief weight "
        "(|z_300(quoted_spread_ticks)|, the only live weighting axis) on "
        "the oir_fbi_zvel_agree weighted-dur champion carrier."
    ),
    compute=compute,
)
