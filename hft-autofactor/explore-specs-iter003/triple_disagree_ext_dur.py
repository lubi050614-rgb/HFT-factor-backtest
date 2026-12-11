"""Explore-lane prototype spec (iter-003 R11, family R11B).

triple_disagree_ext_dur: extremity-weighted triple-disagreement duration --
the trailing-300s DISAGREEMENT share weighted by the squared magnitude of
the most extreme layer, signed by the touch direction (conviction-
concentrated form of triple_disagree_dur).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND duration share
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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
    """sign(touch vel) x conviction-weighted triple-disagreement share."""
    zv = _z(pl.col("iopv_velocity"), W)   # premium velocity layer
    zo = _z(pl.col("oir"), W)             # resting book regime layer
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)               # executable touch layer
    not_all = (~((zv.sign() == zo.sign()) & (zv.sign() == vc.sign()))).cast(pl.Float64)
    # squared extremity weight: tail conviction episodes dominate the average
    wmax = pl.max_horizontal(zv.abs(), zo.abs(), vc.abs()) ** 2
    num = (not_all * wmax).rolling_mean(window_size=W, min_samples=W)
    den = wmax.rolling_mean(window_size=W, min_samples=W)
    den_pos = pl.when(den > 0.0).then(den).otherwise(pl.lit(None, dtype=pl.Float64))
    share = (
        pl.when(den.is_not_null() & (den == 0.0))
        .then(pl.lit(0.0))
        .otherwise(num / den_pos)
    )
    return part.select((share * vc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_disagree_ext_dur",
    mechanism=(
        "Conviction-concentrated cross-layer dissonance: the same three layer "
        "signs as triple_disagree_dur (premium velocity z, resting oir z, "
        "touch-concentration 15s z-velocity), but the trailing-300s "
        "DISAGREEMENT share is weighted by the SQUARED magnitude of the most "
        "extreme layer on each row (a Herfindahl-style conviction "
        "concentration), i.e. a conviction-weighted average rather than a "
        "plain share. Rows where the layers split while one of them is far "
        "out on its own tail dominate the average quadratically, so this "
        "isolates dissonance episodes backed by extreme single-layer "
        "conviction rather than mild sign noise. Resolution of such "
        "high-conviction splits should still follow the executable touch "
        "layer, so the value is signed by the touch direction. The squared "
        "reweighting changes what the series captures versus the admitted "
        "parent: not how OFTEN the layers disagree, but how EXTREME the "
        "disagreement is when it happens. Predicted positive RankIC at "
        "15-900s; warm-up null, never zero-filled."
    ),
    info_set="iopv_velocity, oir, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R11B direction 1: extremity-weighted durations -- the "
        "admitted round-10 triple_disagree_dur (+0.0755@30s, all 5 horizons) "
        "reweighted by the squared |z_300|-scale magnitude of the most-"
        "extreme disagreeing layer."
    ),
    compute=compute,
)
