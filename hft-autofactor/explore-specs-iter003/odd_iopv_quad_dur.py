"""Explore-lane prototype spec (iter-003 R12, family R12A).

odd_iopv_quad_dur: four-layer configuration where resting oir, live ofi_15s
and executable touch-concentration z-velocity all AGREE while the
iopv_velocity z-sign ALONE dissents, signed by the odd premium-flow layer.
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
    """sign(odd iopv) x trailing share of rows where iopv is the odd layer."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    so, sf, st, sp = zo.sign(), zf.sign(), vc.sign(), zp.sign()
    odd = ((so == sf) & (so == st) & (sp != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * sp).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_iopv_quad_dur",
    mechanism=(
        "Fourth dissenter -- premium-flow odd man: the trailing-300s share "
        "of rows where the resting oir z-sign, the live ofi_15s z-sign and "
        "the touch-concentration z-velocity sign all AGREE with each other "
        "while the iopv_velocity z-sign ALONE points the other way, signed "
        "by the odd premium-flow direction. The IOPV velocity ties the ETF "
        "to its underlying basket rather than to its own order book: when "
        "all three local layers are aligned and the cross-market arbitrage "
        "pressure alone dissents, the local consensus has not yet priced a "
        "creation/redemption flow that market makers must eventually honor. "
        "Rounds 8-9 showed premium flow carries signal once it conditions "
        "rather than levels; here it conditions as the sole dissenting "
        "fourth layer. Predicted POSITIVE RankIC: resolution follows the "
        "arbitrage layer. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12A direction 3: adding iopv_velocity z-sign as a "
        "fourth dissenting layer to the round-11 odd-man decomposition."
    ),
    compute=compute,
)
