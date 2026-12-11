"""Explore-lane prototype spec (iter-003 R10, family R10C).

touchconc_oir_mismatch_dur: trailing 300s SHARE of rows where the
touch-concentration z-velocity sign and the resting oir z-sign DISAGREE,
signed by the touch direction -- executable migration vs resting regime.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mismatch share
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
    """sign(touch vel) x trailing share of touch-vs-oir sign mismatch."""
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zo = _z(pl.col("oir"), W)
    mm = (vc.sign() != zo.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_oir_mismatch_dur",
    mechanism=(
        "Executable migration against the resting regime: the trailing-300s "
        "SHARE of rows where the touch-concentration 15s z-velocity sign and "
        "the oir z-sign disagree, signed by the touch direction. Touch "
        "concentration (bid1 share of bid depth5 minus ask1 share of ask "
        "depth5) tracks where queue size is actively migrating at the "
        "tradeable price; oir is the resting top-of-book imbalance. When the "
        "executable touch is migrating one way while the resting regime still "
        "points the other for minutes, one of them is display: the touch is "
        "the costliest layer to maintain (queue-jumping at the tradeable "
        "price) and is the stronger signal, so the mismatch resolves toward "
        "the touch. This is the direct port of the admitted "
        "premium_conc_mismatch_dur economics (which paired premium velocity "
        "with touch) onto the oir-vs-touch pair, isolating the intra-book "
        "resting-vs-executable disagreement. Share/duration form: sustained "
        "disagreement is a regime, instantaneous is noise. Predicted positive "
        "RankIC at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="oir, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R10C family brief: direct port of the admitted "
        "premium_conc_mismatch_dur cross-layer sign-mismatch duration recipe "
        "to the oir-vs-touch-concentration pair, signed by the executable "
        "touch layer."
    ),
    compute=compute,
)
