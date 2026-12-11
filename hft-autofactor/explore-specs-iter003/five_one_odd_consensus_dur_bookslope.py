"""Explore-lane prototype spec (iter-003 R14, family R14C).

five_one_odd_consensus_dur_bookslope: alternate fifth lens -- z_300 of
book_slope (display-slope layer) replaces z_300(iopv_velocity) in the
admitted five-layer one-odd configuration; all five lenses are then
LOCAL-book views (no cross-market axis).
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
    """sign(4-layer consensus) x one-odd share, book_slope as fifth lens."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zs = _z(pl.col("book_slope"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, ss, sw = zo.sign(), zf.sign(), vc.sign(), zs.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == ss) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == ss) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == ss) & (so == sw) & (st != so))
    slp_odd = ((so == sf) & (so == st) & (so == sw) & (ss != so))
    wdi_odd = ((so == sf) & (so == st) & (so == ss) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | slp_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(slp_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * consensus).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_bookslope",
    mechanism=(
        "Alternative fifth lens -- display slope: the exact "
        "one-of-five-dissent configuration of the admitted "
        "five_one_odd_consensus_dur with z_300(book_slope) replacing "
        "z_300(iopv_velocity) as the fifth layer; the set {resting oir, "
        "live ofi_15s, executable touch-conc z-velocity, display "
        "book_slope, deep wdi} is then entirely LOCAL-book -- no "
        "cross-market arbitrage lens. Flagged alternative-universe test: "
        "if the iopv lens contributes mainly book-internal information "
        "(common pressure driver), the slope substitute reproduces the "
        "parent at closer rank distance; if the arbitrage axis is "
        "genuinely incremental, this variant weakens or dedup-dies. The "
        "quote-shape family died as a LEVEL source in R4 but has never "
        "voted as a sign layer inside a consensus aggregate. Predicted "
        "POSITIVE RankIC at 15-300s; dedup vs the parent is the primary "
        "death channel. Warm-up null."
    ),
    info_set="oir, ofi_15s, wdi, book_slope, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14C brief direction (e): alternative fifth layer -- "
        "book_slope z (display-slope layer) replacing iopv_velocity z in "
        "the five_one universe."
    ),
    compute=compute,
)
