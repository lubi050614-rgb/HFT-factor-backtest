"""Explore-lane prototype spec (iter-003 R14, family R14C).

five_one_odd_consensus_dur_x_spreadz_abs: the admitted five-layer
single-dissent consensus duration multiplied by
|z_300(quoted_spread_ticks)| -- spread-z as a continuous conviction weight
on a consensus carrier (untested combination).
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
    """five_one consensus duration scaled by |z_300(spread)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    zw = _z(pl.col("wdi"), W)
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
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((share * consensus * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_x_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the five-layer consensus: the "
        "admitted five_one_odd_consensus_dur (15s +0.1474, t 28.0) "
        "multiplied by |z_300(quoted_spread_ticks)|. Spread-z was the "
        "ONLY live interaction dimension through R3/R4 and the only live "
        "weighting axis on quads (R13A w_spreadz_abs), but has never been "
        "applied to a consensus-aggregate carrier. A supermajority formed "
        "under an UNUSUAL spread state carries extra information: a "
        "widened quote marks stressed, adverse-selection-prone quoting "
        "where committed one-sided consensus is expensive to maintain, an "
        "unusually tight quote marks competitive urgency; constant-spread "
        "windows map to neutral zero and the signal concentrates in "
        "rare-spread episodes. Predicted POSITIVE RankIC at 15-300s; "
        "sparsity under the |mean IC| >= 0.03 floor is the main death "
        "channel. Warm-up null."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, quoted_spread_ticks, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14C brief direction (f): consensus x spread-z -- "
        "five_one multiplied by |z_300(quoted_spread_ticks)|, the only "
        "live weighting axis, untested on consensus carriers."
    ),
    compute=compute,
)
