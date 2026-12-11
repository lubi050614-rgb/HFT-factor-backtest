"""Explore-lane prototype spec (iter-003 round 15, family R15C).

ofi_fbi_zvel_agree_meanrun_w_ofi_abs: BASE PORT of the weighted-dur recipe
-- mean length of ofi_15s-vs-full-book z-velocity agreement episodes in the
trailing 300s (aggressor flow x deep reserve), signed by the ofi velocity
and weighted by |z_300(ofi_15s)|.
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
    """sign(ofi vel) x |z_300(ofi_15s)| x mean ofi/fbi episode length."""
    zf = _z(pl.col("ofi_15s"), W)
    zb = _z(_fullbook_imb(), W)
    vf = zf - zf.shift(LAG)   # aggressor-flow z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vf.sign() == vb.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return part.select((mean_run * vf.sign() * zf.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_fbi_zvel_agree_meanrun_w_ofi_abs",
    mechanism=(
        "Base port of the champion weighted-dur recipe to the executed-"
        "flow pair: the mean length of episodes in the trailing 300s where "
        "the aggressor-flow (ofi_15s) z-velocity and the full-book "
        "z-velocity point the same way, signed by the flow velocity and "
        "weighted by |z_300(ofi_15s)|. This pair couples the EXECUTED "
        "taker layer to the deep reserve layer: long agreement episodes "
        "mean aggressive trades and resting-inventory motion stayed "
        "jointly one-directional for minutes -- demand-driven displacement "
        "confirmed on both the taking and the posting side. Weighted "
        "duration is the live substrate and |z| weights are the live "
        "class; the pair itself is new to the lineage. Predicted positive "
        "RankIC at 15-300s; the |mean IC| >= 0.03 floor on a new base "
        "pair and rho against the oir_fbi champion lineage are the main "
        "death channels. Warm-up null, never zero-filled."
    ),
    info_set="ofi_15s, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R15C brief direction (c): weighted-dur base port -- "
        "ofi x fbi zvel agreement weighted by |z_300(ofi_15s)|."
    ),
    compute=compute,
)
