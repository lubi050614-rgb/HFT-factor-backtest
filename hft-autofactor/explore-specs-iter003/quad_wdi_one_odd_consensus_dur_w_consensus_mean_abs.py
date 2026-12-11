"""Explore-lane prototype spec (iter-003 R14, family R14C).

quad_wdi_one_odd_consensus_dur_w_consensus_mean_abs: conviction-scaled form
of the admitted quad_wdi_one_odd_consensus_dur -- the deep-book four-layer
single-dissent consensus duration weighted by the MEAN |z_300| of the three
AGREEING layers.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND one-odd share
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
    """sign(3-layer consensus) x mean |z| of agreeing trio x one-odd share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sw) & (st != so))
    wdi_odd = ((so == sf) & (so == st) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    mag_sum = zo.abs() + zf.abs() + vc.abs() + zw.abs()
    odd_mag = (
        pl.when(oir_odd).then(zo.abs())
        .when(ofi_odd).then(zf.abs())
        .when(tou_odd).then(vc.abs())
        .when(wdi_odd).then(zw.abs())
        .otherwise(pl.lit(0.0))
    )
    consensus_mag = (mag_sum - odd_mag) / 3.0
    return part.select((share * consensus * consensus_mag).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_wdi_one_odd_consensus_dur_w_consensus_mean_abs",
    mechanism=(
        "Conviction-scaled deep-book supermajority: the admitted "
        "quad_wdi_one_odd_consensus_dur (R13 wdi quartet -- resting oir, "
        "live ofi_15s, executable touch-conc z-velocity and deep wdi z, "
        "the LOCAL-book sibling of the iopv quartet) weighted by the MEAN "
        "|z_300| of the three AGREEING layers. Project law through "
        "R11/R12/R13: conviction-weighting patricides the unweighted "
        "consensus parent; both wdi carriers were admitted UNWEIGHTED in "
        "R13, so the weighting law has never been applied to them. A "
        "1-vs-3 state whose agreeing resting/live/executable views are all "
        "stretched far out on the tail is the version the deep dissenting "
        "queue must concede hardest. Predicted POSITIVE RankIC at 15-900s; "
        "warm-up null."
    ),
    info_set="oir, ofi_15s, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14C brief direction (d): wdi consensus weighting -- "
        "the patricide recipe (mean |z| of the agreeing layers) on the "
        "R13-admitted wdi quartet carrier."
    ),
    compute=compute,
)
