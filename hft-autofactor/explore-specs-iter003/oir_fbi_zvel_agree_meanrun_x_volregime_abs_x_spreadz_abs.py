"""Explore-lane prototype spec (iter-003 round 18, family R18A).

oir_fbi_zvel_agree_meanrun_x_volregime_abs_x_spreadz_abs: DOUBLE-CONDITION
composite on the oir_fbi meanrun port -- mean touch-vs-full-book agreement
episode length weighted by BOTH |z_300(rv_300s)| and
|z_300(quoted_spread_ticks)|, signed by the touch velocity; the double the
wdi twin posted ret 1.58 with.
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
    """sign(touch vel) x mean run x |rv z| x |spread z|."""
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
    zv = _z(pl.col("rv_300s"), W)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (mean_run * vo.sign() * zv.abs() * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_agree_meanrun_x_volregime_abs_x_spreadz_abs",
    mechanism=(
        "Double-condition composite on the oir_fbi meanrun port: the "
        "admitted oir_fbi_zvel_agree_meanrun carrier (mean length of "
        "trailing-300s episodes where the touch-of-book z-velocity "
        "and the full-book z-velocity point the same way, signed by "
        "the touch velocity) weighted by |z_300(rv_300s)| AND "
        "|z_300(quoted_spread_ticks)| jointly -- the exact double the "
        "wdi twin posted ret 1.58 with in R17C. Composes the two "
        "live weighting laws: volregime (the pure-magnitude axis near-"
        "orthogonal to book constructions, R17's king lens) and "
        "spread-z (the only interaction dimension that keeps "
        "strengthening OOS, retention > 1 enhancement). Both are "
        "state-rarity lenses orthogonal to the carrier construction "
        "and to each other: a touch-vs-reserve coherence run holding "
        "under BOTH a non-routine volatility state and a non-routine "
        "quoting-cost backdrop is conviction persisting through the "
        "most adverse conditions, where each unbroken episode row "
        "carries extra commitment. Gate (runner-baked): split = "
        "\"train 55d / OOS 10d + 1d embargo, purged day-blocked walk-"
        "forward\"; criteria = \"RankIC-primary: per horizon IS+OOS "
        "Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean "
        "IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85.\" Predicted POSITIVE RankIC "
        "at 15-900s; double-product sparsity under the IC floor and "
        "dedup rho against the single-volregime sibling, the spread-z "
        "weighted parent and the wdi-twin double are the death "
        "channels. Warm-up null, never zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, rv_300s, quoted_spread_ticks",
    inspiration=(
        "iter-003 R18A brief direction 10: volregime x spread-z "
        "double-condition on the oir_fbi meanrun port -- the wdi-twin "
        "double is admitted (ret 1.58), the oir port's is untested."
    ),
    compute=compute,
)
