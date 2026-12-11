"""Explore-lane prototype spec (iter-003 round 17, family R17C).

wdi_fbi_zvel_agree_meanrun_x_volregime_abs_x_spreadz_abs: DOUBLE-CONDITION
composite on the all-5-horizon wdi x fbi meanrun carrier -- mean agreement
episode length weighted by BOTH |z_300(rv_300s)| and |z_300(quoted_spread_ticks)|,
signed by the wdi velocity.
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
    """sign(wdi vel) x mean run x |rv z| x |spread z|."""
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
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (mean_run * vw.sign() * zv.abs() * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_x_volregime_abs_x_spreadz_abs",
    mechanism=(
        "Double-condition composite on the second dur carrier: the "
        "admitted all-5-horizon wdi x fbi port (mean length of "
        "trailing-300s episodes where the 5-level depth-weighted "
        "z-velocity and the full-book z-velocity point the same way, "
        "signed by the wdi velocity) weighted by |z_300(rv_300s)| AND "
        "|z_300(quoted_spread_ticks)| jointly. This composes the two "
        "live weighting laws: the R16D volregime lens (orthogonal "
        "magnitude axis) and the spread-z axis (the ONLY live "
        "interaction dimension, retention > 1 OOS enhancement). Both "
        "are state-rarity lenses orthogonal to the book construction "
        "and to each other. A depth-vs-reserve coherence run holding "
        "under BOTH unusual volatility AND a non-routine spread backdrop "
        "is conviction persisting through the most adverse quoting "
        "conditions -- either stretched or compressed quote width under "
        "turbulence marks non-routine commitment. Predicted POSITIVE "
        "RankIC at 15-900s; double-product sparsity under the |mean IC| "
        ">= 0.03 floor and dedup rho against the single-lens siblings "
        "(agree_max, spread-z, volregime) are the primary death "
        "channels. Warm-up null, never zero-filled."
    ),
    info_set="wdi, total_bid_vol, total_ask_vol, rv_300s, quoted_spread_ticks",
    inspiration=(
        "iter-003 R17C brief direction 2: volregime x spread-z double-"
        "condition multiplication -- the two live weighting laws "
        "composed on the wdi x fbi meanrun carrier."
    ),
    compute=compute,
)
