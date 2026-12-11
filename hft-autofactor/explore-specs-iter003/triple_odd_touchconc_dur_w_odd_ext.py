"""Explore-lane prototype spec (iter-003 R12, family R12A).

triple_odd_touchconc_dur_w_odd_ext: conviction-concentrated odd-touch
duration -- the admitted executable-touch odd-man dissent share weighted by
the SQUARED magnitude of the ODD touch layer's own z-velocity.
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
    """sign(odd touch) x conviction-weighted touch odd-man share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    odd = ((so == sf) & (st != so)).cast(pl.Float64)
    # squared odd-layer extremity: tail conviction episodes dominate
    wodd = vc.abs() ** 2
    num = (odd * wodd).rolling_mean(window_size=W, min_samples=W)
    den = wodd.rolling_mean(window_size=W, min_samples=W)
    den_pos = pl.when(den > 0.0).then(den).otherwise(pl.lit(None, dtype=pl.Float64))
    share = (
        pl.when(den.is_not_null() & (den == 0.0))
        .then(pl.lit(0.0))
        .otherwise(num / den_pos)
    )
    return part.select((share * st).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_odd_touchconc_dur_w_odd_ext",
    mechanism=(
        "Conviction-concentrated executable-touch dissent: the admitted "
        "triple_odd_touchconc_dur cell (trailing-300s share of rows where "
        "the resting oir z-sign and the live ofi_15s z-sign agree while the "
        "touch-concentration z-velocity sign alone dissents, signed by the "
        "odd touch direction) reweighted Herfindahl-style by the SQUARED "
        "magnitude of the odd touch layer's own z-velocity. The round-11 "
        "reading of this cell is that a touch layer migrating alone against "
        "both the resting regime and the live stream is committed and "
        "therefore informed; squaring the odd layer's extremity "
        "concentrates the average on the episodes where that lone touch "
        "migration is most pronounced, i.e. the most expensive and most "
        "informed postures. The value keeps the odd touch sign, so the "
        "hypothesis is POSITIVE RankIC, a sharpened version of the parent. "
        "Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12A direction 1: extremity weighting of the DECOMPOSED "
        "touchconc-odd cell (round-11 admitted, +0.0876 at 30s), using the "
        "squared-odd-layer idiom of the admitted "
        "touchconc_ofi_mismatch_ext_dur."
    ),
    compute=compute,
)
