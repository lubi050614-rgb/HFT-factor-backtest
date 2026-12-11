"""Explore-lane prototype spec (iter-003 R12, family R12D).

triple_odd_touchconc_dur_w_touchzvel_abs: conviction-scaled form of the
admitted triple_odd_touchconc_dur -- the touch-odd-man dissent duration
weighted continuously by |z_300| of the touch-concentration z-velocity
(extremeness of the lone executable migration).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND odd-man share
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
    """sign(odd touch) x |z_300(touch zvel)| x odd-man share; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    odd = ((so == sf) & (st != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    wt = _z(vc, W).abs()  # extremeness of the lone migration itself
    return part.select((share * st * wt).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_odd_touchconc_dur_w_touchzvel_abs",
    mechanism=(
        "Conviction-scaled executable dissent: the admitted "
        "triple_odd_touchconc_dur -- trailing-300s share of rows where the "
        "touch-concentration 15s z-velocity alone dissents against agreeing "
        "oir and ofi_15s layers, signed by the odd touch -- multiplied by "
        "|z_300 of the touch z-velocity|. The parent tests whether the "
        "executable layer leads resolution even when it stands alone "
        "against both slower layers; the weighting asks whether only "
        "EXTREME lone migrations do: a touch racing far out on its own "
        "against the resting regime and the live stream is the most "
        "committed, costliest posture, and if it is informed the scaled "
        "value should concentrate the parent's signal there. Duration "
        "stays a plain frequency share (champion w_oir_abs recipe, row "
        "scaling). Predicted positive RankIC like the parent; warm-up "
        "null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12D brief direction 4: port the round-11 w_oir_abs "
        "magnitude-weighting recipe onto the admitted "
        "triple_odd_touchconc_dur, weighting by the lone executable "
        "migration's own extremeness."
    ),
    compute=compute,
)
