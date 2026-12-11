"""Explore-lane prototype spec (iter-003 R15, family R15A).

five_one_odd_consensus_dur_premiumlevel_x_spreadz_abs: SPREAD-Z x DURATION
composite on the premiumlevel-LENS carrier -- the admitted five-layer
one-odd consensus duration with the gap-LEVEL lens further weighted by
|z_300(quoted_spread_ticks)|.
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
    """sign(4-layer consensus) x one-odd share x |spread z|, LEVEL lens."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zg = _z(pl.col("iopv_premium"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sg, sw = zo.sign(), zf.sign(), vc.sign(), zg.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sg) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sg) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sg) & (so == sw) & (st != so))
    gap_odd = ((so == sf) & (so == st) & (so == sw) & (sg != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sg) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | gap_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(gap_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((share * consensus * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_premiumlevel_x_spreadz_abs",
    mechanism=(
        "Spread-z x duration composite on the premiumlevel-LENS carrier: "
        "the admitted five-layer one-odd consensus duration with "
        "z_300(iopv_premium) as the fifth lens (R14 admission at "
        "+0.1639, t 25.0) multiplied by |z_300(quoted_spread_ticks)|. "
        "The supermajority-with-one-dissenter configuration says the "
        "lone dissenter is the queue that must concede, and the "
        "premium-LEVEL lens conditions that structure on a stretched "
        "cross-market gap STATE; composing with the only live weighting "
        "axis asks whether the concession regularity is stronger when "
        "the five-view structure sits under an unusual spread backdrop "
        "(stressed wide quoting or urgent tight quoting) rather than a "
        "routine one. Constant-spread windows weight neutral zero, "
        "concentrating the carrier in rare-spread episodes; spread-z "
        "weighting kept retention 1.24-1.82 on every R14 admission. "
        "Predicted POSITIVE RankIC at 15-300s in the consensus "
        "direction; rows not in a clean one-odd state carry exact zero; "
        "sparsity under the |mean IC| >= 0.03 floor plus rho against "
        "the unweighted lens parent are the main death channels."
    ),
    info_set=(
        "oir, ofi_15s, wdi, iopv_premium, quoted_spread_ticks, "
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R15A brief direction (a): spread-z x duration "
        "composites in the premiumlevel lineage -- the five_one "
        "premiumlevel-lens consensus carrier weighted by "
        "|z_300(quoted_spread_ticks)|."
    ),
    compute=compute,
)
