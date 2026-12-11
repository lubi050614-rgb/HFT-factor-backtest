"""Explore-lane prototype spec (iter-003 round 17, family R17C).

odd_wdi_quad_dur_x_volregime_abs_x_spreadz_abs: DOUBLE-CONDITION composite on
the deep odd-man carrier -- odd-man duration weighted by BOTH |z_300(rv_300s)|
(the R16D champion lens) and |z_300(quoted_spread_ticks)| (the ret>1
spread-z OOS-enhancement axis), signed by the odd depth layer.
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
    """sign(odd wdi) x odd share x |rv z| x |spread z|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    zv = _z(pl.col("rv_300s"), W)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((share * sw * zv.abs() * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_x_volregime_abs_x_spreadz_abs",
    mechanism=(
        "Double-condition composite on the deep odd-man carrier: the "
        "admitted odd_wdi_quad_dur (trailing-300s share of rows where "
        "resting oir, live ofi_15s and executable touch-conc z-velocity "
        "all agree while deep wdi ALONE dissents, signed by the odd "
        "depth layer) weighted by |z_300(rv_300s)| AND "
        "|z_300(quoted_spread_ticks)| jointly. This composes the two "
        "live weighting laws: the R16D volregime lens (strongest "
        "fifth-layer axis on negative-sign carriers, orthogonal "
        "magnitude) and the spread-z axis (the ONLY live interaction "
        "dimension, retention > 1 OOS enhancement across the R14/R15 "
        "composites). Both axes are MAGNITUDE / state rarity lenses "
        "orthogonal to the book construction of the odd-man share and "
        "to each other (realized variance vs quote width). A lone depth "
        "dissent holding under BOTH unusual volatility AND a non-routine "
        "spread backdrop is the rarest, most decisive absorption "
        "environment the continuation can resolve -- wide quotes mark a "
        "quoter holding the tilted book through turbulence, tight quotes "
        "mark urgency to trade through it. Predicted POSITIVE RankIC "
        "signed by the odd wdi at 15-900s; double-product sparsity under "
        "the |mean IC| >= 0.03 floor and dedup rho against the single-"
        "lens siblings (agree_max, spread-z, volregime) are the primary "
        "death channels. Warm-up null, exact zero outside odd rows."
    ),
    info_set="oir, ofi_15s, wdi, rv_300s, quoted_spread_ticks, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R17C brief direction 2: volregime x spread-z double-"
        "condition multiplication -- the two live weighting laws "
        "composed on the deep odd-man carrier."
    ),
    compute=compute,
)
