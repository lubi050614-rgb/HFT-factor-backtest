"""Explore-lane prototype spec (iter-003 R15, family R15B).

five_one_odd_consensus_dur_150s: duration window scan -- the plain
five-layer one-odd consensus carrier with the trailing SHARE window
shortened from 300s to 150s (lens z-states still measured at 300s).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W_Z = 100  # 100 x 3s rows = 300s trailing window for the lens z-states
W_D = 50   # 50 x 3s rows = 150s trailing window for the one-odd share (scan)
LAG = 5    # 5 x 3s rows = 15s velocity lookback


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
    """sign(4-layer consensus) x trailing-150s share of one-odd rows."""
    zo = _z(pl.col("oir"), W_Z)
    zf = _z(pl.col("ofi_15s"), W_Z)
    zc = _z(_touch_conc_asym(), W_Z)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W_Z)
    zw = _z(pl.col("wdi"), W_Z)
    so, sf, st, sp, sw = zo.sign(), zf.sign(), vc.sign(), zp.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sp) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sp) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sp) & (so == sw) & (st != so))
    iop_odd = ((so == sf) & (so == st) & (so == sw) & (sp != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sp) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | iop_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W_D, min_samples=W_D)
    return part.select((share * consensus).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_150s",
    mechanism=(
        "Duration window scan of the five-layer carrier: the plain "
        "five_one one-odd share -- trailing share of rows where exactly "
        "one of {resting oir, live ofi_15s, executable touch-conc "
        "z-velocity, iopv_velocity z, deep wdi z} dissents, signed by "
        "the four-layer consensus -- with the DURATION aggregation "
        "window shortened from 300s to 150s while the lens z-states "
        "stay measured at 300s. The admitted parent couples share and "
        "z at 300s; this decouples them to scan the duration horizon "
        "axis. A 150s share reacts twice as fast to regime entry/exit: "
        "if supermajority episodes earn their continuation early (the "
        "first 1-2 minutes of a committed episode carry most of the "
        "drift), the shorter window concentrates the signal; if "
        "duration itself is the signal (sustained commitment over 5 "
        "minutes), the parent wins. Predicted POSITIVE RankIC at "
        "15-300s (shifted toward the short end); dedup vs the 300s "
        "parent is the primary death channel. Warm-up null, exact zero "
        "outside one-odd rows."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R15B brief direction (d): FIVE_ONE duration window/"
        "form scan -- alternative trailing-share window (50 rows = "
        "150s) on the plain five_one carrier."
    ),
    compute=compute,
)
