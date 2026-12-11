"""Explore-lane prototype spec (iter-003 round 17, family R17C).

wdi_fbi_zvel_agree_meanrun_x_volregime_abs: VOLATILITY-REGIME lens port to the
all-5-horizon wdi x fbi meanrun carrier -- mean length of trailing-300s
wdi-vs-full-book z-velocity agreement episodes, signed by the wdi velocity and
weighted by |z_300(rv_300s)| (the lens the R16D champion proved beats the
lead-abs weight on the premiumlevel negative-sign lineage, here transplanted
to a second dur carrier).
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
    """sign(wdi vel) x |rv z| x mean wdi/fbi agreement episode length."""
    zw = _z(pl.col("wdi"), W)
    zb = _z(_fullbook_imb(), W)
    vw = zw - zw.shift(LAG)   # 5-level depth-weighted z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vw.sign() == vb.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    zv = _z(pl.col("rv_300s"), W)
    return part.select((mean_run * vw.sign() * zv.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_x_volregime_abs",
    mechanism=(
        "Volatility-regime lens port to the second dur carrier: the "
        "admitted all-5-horizon wdi x fbi port (mean length of "
        "trailing-300s episodes where the 5-level depth-weighted "
        "z-velocity and the full-book z-velocity point the same way, "
        "signed by the wdi velocity) weighted by |z_300(rv_300s)| "
        "instead of the agree_max belief weight that won in R16C. The "
        "R16D law: on the premiumlevel negative-sign lineage the "
        "volregime lens beat the lead-abs weight (rho 0.9441 true "
        "replacement, third generation of that lineage), and realized "
        "variance is a pure MAGNITUDE axis expected near-ORTHOGONAL to "
        "the book construction of any carrier -- so it is the sharpest "
        "test of whether the lens transfers off its discovery carrier. "
        "A depth-vs-reserve coherence run holding through stretched "
        "volatility is a regime surviving turbulence (costliest to "
        "maintain), and one holding through compressed volatility is "
        "quiet accumulation; either non-routine vol state should "
        "concentrate the continuation, while vol-neutral windows carry "
        "near-zero weight. Predicted POSITIVE RankIC at 15-900s like "
        "the parent; dedup rho against the admitted agree_max / w_wdi "
        "siblings is the primary death channel. Warm-up null, never "
        "zero-filled."
    ),
    info_set="wdi, total_bid_vol, total_ask_vol, rv_300s",
    inspiration=(
        "iter-003 R17C brief direction 1: volregime lens transplant to "
        "other dur carriers -- the wdi x fbi meanrun port, which in R16 "
        "was only weighted by agree_max, now gets the volatility-regime "
        "axis the R16D champion proved alive."
    ),
    compute=compute,
)
