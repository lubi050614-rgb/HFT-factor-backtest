"""Explore-lane prototype spec (iter-003 round 18, family R18B).

ofi_fbi_zvel_ts_agree_spell_w_ltshare_abs: TRADE-PARTICIPATION lens weighting
of the timescale-confirmation spell carrier -- live length of the CURRENT
unbroken ofi-vs-full-book z-velocity agreement episode that holds at BOTH the
15s and 60s velocity scales, signed by the 15s ofi velocity and weighted by
|z_300(large_trade_share_60s)|; second watchlist-directed differentiator of
the ts_agree x plain-spell pair at rho 0.844.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
LAG15 = 5          # 5 x 3s rows = 15s velocity lookback
LAG60 = 20         # 20 x 3s rows = 60s velocity lookback
MS_PER_ROW = 3000.0  # snapshots are 3s apart


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid - total_ask)/(total_bid + total_ask); null on empty book."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(v15 ofi) x |z_300(ltshare)| x current 15s&60s agree spell."""
    zf = _z(pl.col("ofi_15s"), W)
    zb = _z(_fullbook_imb(), W)
    vf15 = zf - zf.shift(LAG15)   # aggressor-flow z-velocity, 15s scale
    vb15 = zb - zb.shift(LAG15)   # full-book z-velocity, 15s scale
    vf60 = zf - zf.shift(LAG60)   # aggressor-flow z-velocity, 60s scale
    vb60 = zb - zb.shift(LAG60)   # full-book z-velocity, 60s scale
    g15 = vf15.sign() == vb15.sign()
    g60 = vf60.sign() == vb60.sign()
    g = (g15 & g60).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    zp = _z(pl.col("large_trade_share_60s"), W)
    return part.select((spell * vf15.sign() * zp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_fbi_zvel_ts_agree_spell_w_ltshare_abs",
    mechanism=(
        "Trade-participation lens on the timescale-confirmation spell: "
        "the live length of the CURRENT unbroken episode in which the "
        "aggressor-flow (ofi_15s) and full-book z-velocities point the "
        "same way at BOTH the 15s and the 60s velocity scales, signed by "
        "the 15s ofi velocity and weighted by |z_300("
        "large_trade_share_60s)|; zero outside an active multi-scale "
        "agreement episode; warm-up null. Watchlist-directed strike, "
        "second differentiator: the admitted ts_agree carrier sits at "
        "rho 0.844 against the single-scale spell -- inside replacement "
        "range -- and has only the ofi-abs weight so far. The "
        "participation axis is the REGIME lens (how much of the tape's "
        "volume is institutional-size prints, unsigned) as opposed to "
        "the directional ltns axis: a cross-scale taker/reserve "
        "coherence that builds while large-print participation is "
        "ITSELF stretched is reserve being re-posted in step with "
        "institutional activity -- the costliest, most information-laden "
        "multi-scale agreement regime -- while the same coherence on a "
        "participation-neutral tape is routine rotation the weight "
        "suppresses. The ltshare axis won the watchlist strike on the "
        "wdi fade dur carrier in R17 (rho 0.9468 patricide), so the "
        "participation weighting increment is proven alive on at least "
        "one carrier. Split: train 55d / OOS 10d + 1d embargo, purged "
        "day-blocked walk-forward. Criteria: RankIC-primary: per horizon "
        "IS+OOS Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean "
        "IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85. Predicted POSITIVE RankIC at "
        "15-300s; dedup rho against the admitted ofi_fbi spell carriers "
        "(and the ltns sibling of this batch) is the primary death "
        "channel."
    ),
    info_set="ts_ms, ofi_15s, total_bid_vol, total_ask_vol, large_trade_share_60s",
    inspiration=(
        "iter-003 R18B brief watchlist pair 1: ofi_fbi ts_agree spell x "
        "plain agree spell at rho 0.844 -- second differentiator, the "
        "unsigned participation lens on the ts_agree carrier (R17 "
        "watchlist win of ltshare on the wdi fade dur carrier)."
    ),
    compute=compute,
)
