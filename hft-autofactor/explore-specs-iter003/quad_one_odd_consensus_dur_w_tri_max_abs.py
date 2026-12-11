"""Explore-lane prototype spec (iter-003 R13, family R13C).

quad_one_odd_consensus_dur_w_tri_max_abs: conviction-scaled form of the
admitted quad_one_odd_consensus_dur -- the 1-vs-3 single-dissent share
weighted by the max |z_300| across the three AGREEING consensus layers.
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
    """consensus sign x trio max |z| x one-odd share; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    so, sf, st, sp = zo.sign(), zf.sign(), vc.sign(), zp.sign()
    zvc = _z(vc, W)  # touch layer measured by extremeness of its migration
    # which single layer (if any) is the lone dissenter
    oir_odd = ((sf == st) & (sf == sp) & (so != sf))
    ofi_odd = ((so == st) & (so == sp) & (sf != so))
    tou_odd = ((so == sf) & (so == sp) & (st != so))
    iop_odd = ((so == sf) & (so == st) & (sp != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | iop_odd).cast(pl.Float64)
    # consensus = the sign shared by the three agreeing layers
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    # conviction of the CONSENSUS trio: max |z| over the three agreeing
    # layers (excluding the lone dissenter in each case)
    tri_max = (
        pl.when(oir_odd).then(pl.max_horizontal(zf.abs(), zvc.abs(), zp.abs()))
        .when(ofi_odd).then(pl.max_horizontal(zo.abs(), zvc.abs(), zp.abs()))
        .when(tou_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zp.abs()))
        .when(iop_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs()))
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * consensus * tri_max).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_one_odd_consensus_dur_w_tri_max_abs",
    mechanism=(
        "Conviction-scaled supermajority consensus: the admitted "
        "quad_one_odd_consensus_dur -- trailing-300s share of rows where "
        "EXACTLY ONE of the four layer signs (resting oir, live ofi_15s, "
        "executable touch-concentration z-velocity, iopv_velocity z) "
        "dissents from the other three, signed by the three-layer consensus "
        "direction -- multiplied by the MAX |z_300| across the three "
        "AGREEING layers. The parent's claim is that a clean 1-vs-3 "
        "supermajority is the market's freshest committed view and the lone "
        "dissenter concedes; the weighting adds that the concession is "
        "fastest and most certain when the majority itself sits far out on "
        "its tails -- a stretched consensus trio leaves the lone queue no "
        "room to be re-joined. Weighting by the AGREEING side's conviction "
        "is the round-12 champion recipe (w_agree_max_abs on the odd-oir "
        "base), here moved OFF the odd-oir base onto the aggregate "
        "consensus base to stay clear of the microprice_dev proxy wall. "
        "Predicted POSITIVE RankIC. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13C direction (b): conviction-scaled consensus -- weight "
        "the admitted 1-vs-3 aggregate by the max |z| of the consensus "
        "trio, avoiding the odd-oir weighting wall."
    ),
    compute=compute,
)
