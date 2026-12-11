"""Explore-lane prototype spec (iter-003 R13, family R13C).

quad_wdi_one_odd_consensus_dur: four-layer sign configuration with the DEPTH
layer -- trailing share of rows where EXACTLY ONE of {oir, ofi_15s,
touchconc z-velocity, wdi z} dissents from the other three, signed by the
three-layer consensus direction.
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
    """sign(3-layer consensus) x share of exactly-one-dissent rows (wdi 4th)."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    # which single layer (if any) is the lone dissenter
    oir_odd = ((sf == st) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sw) & (st != so))
    wdi_odd = ((so == sf) & (so == st) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | wdi_odd).cast(pl.Float64)
    # consensus = the sign shared by the three agreeing layers
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * consensus).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_wdi_one_odd_consensus_dur",
    mechanism=(
        "Depth-layer supermajority consensus: the trailing-300s share of "
        "rows where EXACTLY ONE of the four layer signs -- resting oir, "
        "live ofi_15s, executable touch-concentration z-velocity and the "
        "5-level DEPTH imbalance wdi z -- dissents from the other three, "
        "signed by the three-layer consensus direction. This is the "
        "round-12 champion one-odd-man aggregate with the iopv arbitrage "
        "leg swapped for the deep-book leg: wdi looks past the top of book "
        "into the full 5-level queue, so this quartet spans resting, live, "
        "executable and DEPTH views of the LOCAL book rather than the "
        "cross-market view. Round 12 established wdi as an independent, "
        "live third book lens (not redundant with oir/ofi), so the clean "
        "1-vs-3 state among these four should carry the same continuation "
        "logic as the parent: the lone dissenter is the queue that must "
        "concede, POSITIVE RankIC. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13C direction (d): add the wdi depth layer as fourth "
        "member of the round-12 one-odd-man consensus aggregate."
    ),
    compute=compute,
)
