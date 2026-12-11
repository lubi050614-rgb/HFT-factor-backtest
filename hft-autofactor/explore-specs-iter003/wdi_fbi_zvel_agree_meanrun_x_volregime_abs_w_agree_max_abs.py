"""Explore-lane prototype spec (iter-003 round 18, family R18B).

wdi_fbi_zvel_agree_meanrun_x_volregime_abs_w_agree_max_abs: DOUBLE WEIGHTING
composing the two near-collinear watchlist parents (volregime x agree_max,
rho 0.809) of the wdi x fbi meanrun carrier into ONE factor -- mean length
of trailing-300s wdi-vs-full-book z-velocity agreement episodes, signed by
the wdi velocity and weighted by BOTH |z_300(rv_300s)| and the max |z_300|
of the two agreeing layers.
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
    """sign(wdi vel) x |rv z| x agree_max x mean agreement episode length."""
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
    agree_max = pl.max_horizontal(zw.abs(), zb.abs())
    return part.select(
        (mean_run * vw.sign() * zv.abs() * agree_max).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_x_volregime_abs_w_agree_max_abs",
    mechanism=(
        "Double weighting composing BOTH watchlist parents into one "
        "factor: the admitted all-5-horizon wdi x fbi meanrun carrier "
        "(mean length of trailing-300s episodes where the 5-level "
        "depth-weighted z-velocity and the full-book z-velocity point "
        "the same way, signed by the wdi velocity) weighted "
        "simultaneously by |z_300(rv_300s)| AND by the MAX |z_300| of "
        "the two agreeing layers. Watchlist pair 4: the volregime-"
        "weighted and agree_max-weighted versions of this carrier sit at "
        "rho 0.809 -- replacement range -- and the double weighting of "
        "two correlated parents can exceed both: episodes where BOTH "
        "axes are stretched are the rare windows in which a long depth-"
        "vs-reserve coherence run holds through a NON-ROUTINE volatility "
        "regime (turbulence survived or quiet accumulation) while the "
        "most stretched layer is ALSO far out on its tail -- maximal "
        "regime conviction priced in both the market's amplitude axis "
        "and the book's commitment axis; any single-axis-neutral window "
        "is multiplicatively suppressed. Each single-axis weight was "
        "admitted (volregime all five horizons, agree_max R16C), so the "
        "composition's dedup test is whether the joint product keeps "
        "enough independent rank to stand. Split: train 55d / OOS 10d + "
        "1d embargo, purged day-blocked walk-forward. Criteria: "
        "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup |Spearman|<="
        "0.85. Predicted POSITIVE RankIC at 15-900s; dedup rho against "
        "the two admitted single-weight parents is the primary death "
        "channel. Warm-up null, never zero-filled."
    ),
    info_set="wdi, total_bid_vol, total_ask_vol, rv_300s",
    inspiration=(
        "iter-003 R18B brief watchlist pair 4: wdi_fbi meanrun "
        "volregime x agree_max weightings at rho 0.809 -- compose BOTH "
        "near-collinear parents into one stronger double-weighted "
        "factor."
    ),
    compute=compute,
)
