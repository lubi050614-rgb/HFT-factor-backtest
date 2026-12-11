"""Explore-lane prototype spec (iter-003 R14, family R14C).

odd_wdi_quad_dur_w_agree_max_abs: the admitted deep odd-man dissent
duration weighted by the MAX conviction magnitude of the AGREEING visible
trio -- port of the admitted triple_odd_ofi_dur_w_agree_max_abs recipe to
the wdi dissent base.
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
    """sign(odd wdi) x max |z| of agreeing visible trio x odd-wdi share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer measured by extremeness of its migration
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    agree_ext = pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs())
    return part.select((share * sw * agree_ext).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_w_agree_max_abs",
    mechanism=(
        "Opposing-conviction weighting on the deep odd-man base: the "
        "admitted odd_wdi_quad_dur (resting oir, live ofi_15s and "
        "executable touch-conc z-velocity agree while deep wdi z alone "
        "dissents, signed by the odd depth layer) weighted by the MAX of "
        "|z_300(oir)|, |z_300(ofi_15s)| and the touch layer's migration "
        "extremeness -- a direct port of the admitted "
        "triple_odd_ofi_dur_w_agree_max_abs recipe (round-13 top OOS IC "
        "pattern) to the never-weighted wdi dissent base. Dissent against "
        "a conviction-concentrated VISIBLE consensus -- both the resting "
        "regime and the aggressor flow stretched far in the opposing "
        "direction -- marks the strongest absorption environment the deep "
        "queue can face; under the revealed odd-cell regularity the "
        "committed deep dissenter still continues in ITS OWN direction, "
        "and the opposing-conviction weight concentrates exactly the rows "
        "where that continuation is most decisive. Predicted POSITIVE "
        "RankIC signed by the odd wdi at 15-900s; warm-up null."
    ),
    info_set="oir, ofi_15s, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14C brief direction (d): wdi consensus weighting -- "
        "agree-magnitude (max |z| of the agreeing trio) weighting on the "
        "odd_wdi base, the admitted triple-recipe port."
    ),
    compute=compute,
)
