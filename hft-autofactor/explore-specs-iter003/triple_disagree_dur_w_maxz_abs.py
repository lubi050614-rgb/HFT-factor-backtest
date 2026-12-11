"""Explore-lane prototype spec (iter-003 R12, family R12D).

triple_disagree_dur_w_maxz_abs: aggregate-conviction-scaled form of the
admitted triple_disagree_dur -- the three-layer dissonance duration weighted
continuously by the max |z_300|-scale magnitude across the three layers.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND dissonance share
LAG = 5    # 5 x 3s rows = 15s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(touch vel) x max layer |z| x dissonance share; warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)   # premium velocity layer
    zo = _z(pl.col("oir"), W)             # resting book regime layer
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)               # executable touch layer
    sv, so, st = zv.sign(), zo.sign(), vc.sign()
    not_all = (~((sv == so) & (sv == st))).cast(pl.Float64)
    share = not_all.rolling_mean(window_size=W, min_samples=W)
    # each layer's own z_300-scale conviction; the touch layer is measured
    # by the extremeness of its migration velocity (its role in the parent)
    wmax = pl.max_horizontal(zv.abs(), zo.abs(), _z(vc, W).abs())
    return part.select((share * vc.sign() * wmax).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_disagree_dur_w_maxz_abs",
    mechanism=(
        "Aggregate-conviction-scaled cross-layer dissonance: the admitted "
        "triple_disagree_dur -- trailing-300s share of rows where premium-"
        "velocity z, resting oir z and touch-concentration 15s z-velocity "
        "signs are not all equal, signed by the touch -- multiplied by the "
        "MAX across the three layers of each layer's own |z_300|-scale "
        "magnitude. The parent's claim is that high-dissonance regimes "
        "resolve toward the costliest, most executable layer (the touch); "
        "the scaling adds that resolution is strongest when at least one "
        "layer sits far out on its tail -- aggregate conviction of the "
        "split, whichever layer holds it. Distinct from the round-11-dead "
        "triple_disagree_ext_dur: there the share itself was reweighted "
        "into a normalized extremity AVERAGE (frequency -> extremity "
        "reweighting), here the frequency share is preserved and only the "
        "row is scaled (champion w_oir_abs recipe). Predicted positive "
        "RankIC at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="iopv_velocity, oir, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12D brief direction 5: port the round-11 w_oir_abs "
        "magnitude-weighting recipe onto the admitted triple_disagree_dur, "
        "weighting by the max layer conviction across the three layers."
    ),
    compute=compute,
)
