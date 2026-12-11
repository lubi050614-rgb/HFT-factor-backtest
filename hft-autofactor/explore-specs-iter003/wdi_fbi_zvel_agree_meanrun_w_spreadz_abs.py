"""Explore-lane prototype spec (iter-003 round 16, family R16C).

wdi_fbi_zvel_agree_meanrun_w_spreadz_abs: SPREAD-REGIME conditioning on the
all-5-horizon wdi x fbi port -- mean length of trailing-300s wdi-vs-full-
book z-velocity agreement episodes, signed by the wdi velocity and weighted
by |z_300(quoted_spread_ticks)|.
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
    """sign(wdi vel) x |z_300(spread)| x mean wdi/fbi episode length."""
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
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((mean_run * vw.sign() * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_w_spreadz_abs",
    mechanism=(
        "Spread-regime conditioning on the all-5-horizon wdi x fbi port: "
        "the mean length of trailing-300s episodes where the 5-level "
        "depth-weighted z-velocity and the full-book z-velocity point "
        "the same way, signed by the wdi velocity, weighted by "
        "|z_300(quoted_spread_ticks)| -- the one live weighting axis "
        "through R3-R15, whose weighted members kept showing retention "
        "> 1 OOS enhancement (1.84 peak in R15). Depth-vs-reserve "
        "coherence episodes aggregated under an UNUSUAL spread state "
        "carry extra information: an unusually WIDE quote marks "
        "stressed quoting where keeping visible depth and whole-book "
        "reserve jointly one-directional is expensive to maintain, an "
        "unusually TIGHT quote marks competitive urgency; constant-"
        "spread windows map to neutral zero, concentrating the signal "
        "in rare-spread episodes. R16A ports the spell form of this "
        "composition; this spec keeps the admitted trailing-mean carrier "
        "so the spread-z axis is tested on the form that passed all "
        "five horizons. Predicted positive RankIC at 15-300s; sparsity "
        "under the |mean IC| >= 0.03 floor and rho against the admitted "
        "w_wdi_abs parent are the main death channels. Warm-up null, "
        "never zero-filled."
    ),
    info_set="wdi, total_bid_vol, total_ask_vol, quoted_spread_ticks",
    inspiration=(
        "iter-003 R16C brief direction 5b: wdi_fbi port variants -- "
        "x spreadz on the admitted meanrun carrier (spell form already "
        "served by R16A)."
    ),
    compute=compute,
)
