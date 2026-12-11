"""Explore-lane prototype spec (iter-003 R12, family R12A).

triple_odd_touchconc_dur_w_agree_max_abs: odd-touch dissent share weighted
by the max |z_300| of the two AGREEING layers (resting oir + live ofi).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND odd-man share
LAG = 5   # 5 x 3s rows = 15s velocity lookback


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
    """sign(odd touch) x max |z| of agreeing layers x odd-touch share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    odd = ((so == sf) & (st != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    agree_ext = pl.max_horizontal(zo.abs(), zf.abs())
    return part.select((share * st * agree_ext).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_odd_touchconc_dur_w_agree_max_abs",
    mechanism=(
        "Dissent against conviction-concentrated consensus: the admitted "
        "triple_odd_touchconc_dur cell (resting oir z-sign and live "
        "ofi_15s z-sign agree while the touch-concentration z-velocity sign "
        "alone dissents, signed by the odd touch direction) multiplied by "
        "the MAX of |z_300(oir)| and |z_300(ofi_15s)| over the two "
        "AGREEING layers. The executable touch is the costliest layer to "
        "maintain; when it keeps migrating against a resting regime AND a "
        "live stream that are both stretched far in the opposite direction, "
        "the dissent survives the strongest possible opposing pressure and "
        "is therefore the most committed, most informed posture available "
        "to the market. Weighting by the opposing conviction isolates "
        "exactly these episodes. Signed by the odd touch, the hypothesis is "
        "POSITIVE RankIC; a flip to negative would falsify the "
        "touch-anchoring premise. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12A direction 1: conviction-concentrated dissent -- "
        "weighting the decomposed touchconc-odd cell by the extremity of "
        "the two AGREEING layers it stands against."
    ),
    compute=compute,
)
