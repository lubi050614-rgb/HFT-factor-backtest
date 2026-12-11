"""Explore-lane prototype spec (iter-003 R13, family R13C).

odd_wdi_quad_dur: four-layer configuration where resting oir, live ofi_15s
and executable touch-concentration z-velocity all AGREE while the DEPTH
imbalance wdi z-sign ALONE dissents, signed by the odd depth layer.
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
    """sign(odd wdi) x trailing share of rows where wdi is the odd layer."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * sw).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur",
    mechanism=(
        "Fourth dissenter -- depth odd man: the trailing-300s share of rows "
        "where the resting oir z-sign, the live ofi_15s z-sign and the "
        "touch-concentration z-velocity sign all AGREE while the 5-level "
        "depth-imbalance wdi z-sign ALONE points the other way, signed by "
        "the odd depth direction. The round-12 iopv version of this cell "
        "(arbitrage layer as sole dissenter) collapsed out of sample, but "
        "wdi is a different animal: it is the DEEP local book, slower and "
        "larger than the top-of-book oir, and round 12 showed it is an "
        "independent live lens. When the whole visible local consensus -- "
        "top quotes, executed flow and the migrating executable queue -- "
        "leans one way while the deeper 5-level queue alone leans the "
        "other, the depth is either quiet informed placement (iceberg "
        "interest below the surface) or an oversized stale wall; the "
        "revealed odd-cell regularity across rounds 11-12 is that committed "
        "lone dissent continues in ITS OWN direction, so the hypothesis is "
        "POSITIVE RankIC signed by the odd depth layer. Warm-up null, never "
        "zero-filled."
    ),
    info_set="oir, ofi_15s, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13C direction (d): the cleanest single-dissent state "
        "with wdi added as the fourth dissenting layer to the triple "
        "decomposition."
    ),
    compute=compute,
)
