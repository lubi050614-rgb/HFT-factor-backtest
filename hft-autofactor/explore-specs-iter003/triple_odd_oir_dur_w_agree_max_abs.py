"""Explore-lane prototype spec (iter-003 R12, family R12A).

triple_odd_oir_dur_w_agree_max_abs: conviction-concentrated odd-oir duration
-- the admitted resting-odd-man dissent share weighted by the max |z_300| of
the two AGREEING layers (live flow + executable touch).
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
    """sign(odd oir) x max |z| of agreeing layers x odd-oir share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    odd = ((sf == st) & (so != sf)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    agree_ext = pl.max_horizontal(zf.abs(), vc.abs())
    return part.select((share * so * agree_ext).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_odd_oir_dur_w_agree_max_abs",
    mechanism=(
        "Consensus-conviction-scaled resting odd-man dissent: the admitted "
        "triple_odd_oir_dur share (rows where the live ofi_15s z-sign and "
        "the executable touch-concentration z-velocity sign agree while the "
        "resting oir z-sign alone dissents, signed by the odd oir "
        "direction) multiplied by the MAX of |z_300(ofi_15s)| and "
        "|z_300(touch-conc velocity)| over the two AGREEING layers. "
        "Dissent against a conviction-concentrated two-layer consensus -- "
        "both the costliest live stream and the executable queue stretched "
        "far in the same direction -- should break harder than dissent "
        "against a lukewarm consensus, because the resting book must "
        "eventually re-quote into that pressure. Weighting by the opposing "
        "conviction therefore sharpens the stale-quote fade already present "
        "in the parent. Signed by the odd layer, the hypothesis is "
        "NEGATIVE RankIC. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12A direction 1: conviction-concentrated dissent -- "
        "weighting the decomposed oir-odd cell by the extremity of the two "
        "AGREEING layers rather than the odd one."
    ),
    compute=compute,
)
