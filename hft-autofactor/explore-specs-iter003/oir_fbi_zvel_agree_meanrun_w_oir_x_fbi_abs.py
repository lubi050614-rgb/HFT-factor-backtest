"""Explore-lane prototype spec (iter-003 round 15, family R15C).

oir_fbi_zvel_agree_meanrun_w_oir_x_fbi_abs: DOUBLE belief weight on the
champion weighted-dur carrier -- the mean length of touch/deep z-velocity
agreement episodes in the trailing 300s, signed by the touch velocity and
weighted by the product |z_300(oir)| x |z_300(fbi)| (both layers stretched).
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
    """sign(touch vel) x |z_300(oir)| x |z_300(fbi)| x mean run (rows)."""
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
    return part.select(
        (mean_run * vo.sign() * zo.abs() * zb.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_agree_meanrun_w_oir_x_fbi_abs",
    mechanism=(
        "Joint two-layer belief weighting of the champion duration "
        "carrier: the admitted mean length of touch/deep velocity-"
        "agreement episodes in the trailing 300s, signed by the touch "
        "velocity, weighted by the PRODUCT |z_300(oir)| x |z_300(fbi)|. "
        "The product concentrates conviction on episodes where BOTH the "
        "executable touch regime AND the deep reserve layer are "
        "simultaneously stretched -- coherence backed by maximal "
        "committed inventory on both layers at once -- and "
        "multiplicatively discounts episodes where only one layer is "
        "tilted. |z|-magnitude weighting is the live weighting law; the "
        "question is whether the joint-belief cell is a stronger carrier "
        "than either marginal weight, or merely a noisier restatement of "
        "the admitted oir-weighted champion. Predicted positive RankIC at "
        "15-900s; rho >= 0.85 against the admitted w_oir_abs champion is "
        "the primary death channel. Warm-up null, never zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R15C brief direction (a): double composite belief "
        "weight (|z_300(oir)| x |z_300(fbi)|) on the oir_fbi_zvel_agree "
        "weighted-dur champion carrier."
    ),
    compute=compute,
)
