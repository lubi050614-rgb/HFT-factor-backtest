"""Explore-lane prototype spec (iter-003 R15, family R15B).

quad_wdi_one_odd_consensus_dur_w_agree_max_abs_x_spreadz_abs: double
composite on the wdi quartet -- agree_max_abs belief weighting further
multiplied by |z_300(quoted_spread_ticks)|.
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
    """share x consensus x agreeing-max |z| x |z_300(spread)| (wdi quartet)."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer belief = extremeness of its migration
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
    agree_max = (
        pl.when(oir_odd).then(pl.max_horizontal(zf.abs(), zvc.abs(), zw.abs()))
        .when(ofi_odd).then(pl.max_horizontal(zo.abs(), zvc.abs(), zw.abs()))
        .when(tou_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zw.abs()))
        .when(wdi_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs()))
        .otherwise(pl.lit(0.0))
    )
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (share * consensus * agree_max * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="quad_wdi_one_odd_consensus_dur_w_agree_max_abs_x_spreadz_abs",
    mechanism=(
        "Double composite on the deep-book quartet: "
        "quad_wdi_one_odd_consensus_dur weighted by the MAX |z_300| of the "
        "three AGREEING layers (agree_max_abs port) and FURTHER multiplied "
        "by |z_300(quoted_spread_ticks)|. Composes the two second-generation "
        "(a) moves on the wdi carrier at once: conviction-concentration "
        "(max-functional belief weight, touch measured by migration "
        "extremeness z-of-z-velocity) with liquidity-state weighting "
        "(non-routine spread backdrop). A conviction-concentrated 1-vs-3 "
        "deep-book supermajority holding together under an unusual spread is "
        "commitment from belief, conviction-structure and liquidity sides "
        "simultaneously. Tests whether the double-composite recipe that "
        "survived on the five-layer mean carrier also composes on the "
        "max-weighted wdi carrier. Predicted POSITIVE RankIC at 15-300s; "
        "triple-product sparsity under the |mean IC| >= 0.03 floor is the "
        "primary death channel. Warm-up null, exact zero outside one-odd rows."
    ),
    info_set="oir, ofi_15s, wdi, quoted_spread_ticks, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R15B brief direction (a): AGREE_MAX_ABS second "
        "generation -- compose the agree_max_abs wdi port with spread-z "
        "(double composite on the deep-book quartet carrier)."
    ),
    compute=compute,
)
