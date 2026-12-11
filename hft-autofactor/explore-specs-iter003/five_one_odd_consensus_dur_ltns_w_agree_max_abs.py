"""Explore-lane prototype spec (iter-003 R18, family R18D).

five_one_odd_consensus_dur_ltns_w_agree_max_abs: agree_max belief weighting
ported onto the SIGNED block-flow (ltns) fifth-vote carrier -- completing the
round-2 set across all four trade-behavior lenses (ltshare/ntrades/tradegap
patricided at rho ~0.989 in R17D).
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
    """sign(consensus) x max |z| of agreeing quartet x one-odd share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer measured by extremeness of its migration
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sl, sw = zo.sign(), zf.sign(), vc.sign(), zl.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sl) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sl) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sl) & (so == sw) & (st != so))
    blk_odd = ((so == sf) & (so == st) & (so == sw) & (sl != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sl) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | blk_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(blk_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    agree_max = (
        pl.when(oir_odd).then(pl.max_horizontal(zf.abs(), zvc.abs(), zl.abs(), zw.abs()))
        .when(ofi_odd).then(pl.max_horizontal(zo.abs(), zvc.abs(), zl.abs(), zw.abs()))
        .when(tou_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zl.abs(), zw.abs()))
        .when(blk_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zw.abs()))
        .when(wdi_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zl.abs()))
        .otherwise(pl.lit(0.0))
    )
    return part.select((share * consensus * agree_max).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_ltns_w_agree_max_abs",
    mechanism=(
        "Belief-weighting law port onto the signed block-flow LENS "
        "carrier, completing fifth-vote-swap round 2 across all four "
        "trade-behavior lenses: the five-layer one-odd consensus "
        "duration with z_300(large_trade_net_share_60s) as the fifth "
        "vote, weighted by the MAX conviction magnitude among the four "
        "AGREEING layers (touch layer entering by migration extremeness, "
        "z-of-z-velocity, per the admitted convention). The UNWEIGHTED "
        "ltns fifth-vote carrier was built in R16B (as _ltnetshare) and "
        "killed at pooled rho 0.9147 against the tradeimb fifth-vote "
        "sibling; the R17D round-2 law then showed agree_max re-"
        "weighting patricides its unweighted lens parent at rho ~0.989 "
        "on the ltshare/ntrades/tradegap carriers with IC +0.167 to "
        "+0.178 -- belief functional over lens on one-odd consensus "
        "carriers, the lens increment living in the fifth-VOTE slot. "
        "This spec asks whether the same re-weighting rescues the "
        "block-flow lens increment: large_trade_net_share is the SIGNED "
        "net share of the largest ~10% of prints, so the quartet's "
        "dominant conviction axis stretched while institutional net "
        "flow itself leans hard is concession resolved under paid-for "
        "block conviction -- a different footprint from the unsigned "
        "participation (ltshare) twin. Split: train 55d / OOS 10d + 1d "
        "embargo, purged day-blocked walk-forward. Criteria: RankIC-"
        "primary: per horizon IS+OOS Newey-West |t|>=2.0, retention"
        ">=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean IC|>=0.03; "
        "panel |Spearman|<=0.85; pooled dedup |Spearman|<=0.85. "
        "Predicted POSITIVE RankIC at 15-300s in the consensus "
        "direction; rows outside a clean one-odd state carry exact "
        "zero; dedup vs the tradeimb fifth-vote library holder (the "
        "0.9147 wall that killed the unweighted parent) and the three "
        "admitted round-2 agree_max siblings is the primary death "
        "channel. Warm-up null."
    ),
    info_set=(
        "oir, ofi_15s, wdi, large_trade_net_share_60s, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R18D brief directions 1-3: agree_max deepening on the "
        "surviving lens carriers -- the ltns lens completes the round-2 "
        "set across all four trade-behavior lenses (ltshare/ntrades/"
        "tradegap patricided in R17D)."
    ),
    compute=compute,
)
