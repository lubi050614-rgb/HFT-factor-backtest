"""Explore-lane prototype spec (iter-003 round 18, family R18B).

ofi_fbi_zvel_ts_agree_spell_w_ltns_abs: BLOCK-FLOW lens weighting of the
timescale-confirmation spell carrier -- live length of the CURRENT unbroken
ofi-vs-full-book z-velocity agreement episode that holds at BOTH the 15s and
60s velocity scales, signed by the 15s ofi velocity and weighted by
|z_300(large_trade_net_share_60s)|; watchlist-directed differentiation of the
ts_agree x plain-spell pair at rho 0.844.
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
    """sign(v15 ofi) x |z_300(ltns)| x current 15s&60s agree spell (rows)."""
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
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select((spell * vf15.sign() * zl.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_fbi_zvel_ts_agree_spell_w_ltns_abs",
    mechanism=(
        "Block-flow-footprint lens on the timescale-confirmation spell: "
        "the live length of the CURRENT unbroken episode in which the "
        "aggressor-flow (ofi_15s) and full-book z-velocities point the "
        "same way at BOTH the 15s and the 60s velocity scales, signed by "
        "the 15s ofi velocity and weighted by |z_300("
        "large_trade_net_share_60s)|; zero outside an active multi-scale "
        "agreement episode; warm-up null. Watchlist-directed strike: the "
        "admitted ts_agree carrier sits at rho 0.844 against the single-"
        "scale ofi_fbi_zvel_agree_spell_w_ofi_abs -- inside replacement "
        "range -- and the ts_agree carrier has so far ONLY the ofi-abs "
        "weight while the R17C law says the ltns lens true-replaced the "
        "plain ofi-abs spell at rho 0.9539. Porting the winning lens onto "
        "the multi-scale carrier tests whether the replacement increment "
        "transfers to the gated variant: a cross-scale taker/reserve "
        "coherence holding while an unusual signed block-trade footprint "
        "is active is institutional multi-horizon commitment -- BOTH "
        "scalper and allocation flow moving with the deep reserve while "
        "the big money leans one way -- whereas the same coherence under "
        "a footprint-neutral tape may be routine churn the lens "
        "suppresses. The unsigned lens keeps the velocity signing intact. "
        "Split: train 55d / OOS 10d + 1d embargo, purged day-blocked "
        "walk-forward. Criteria: RankIC-primary: per horizon IS+OOS "
        "Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean IC|>="
        "0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; pooled "
        "dedup |Spearman|<=0.85. Predicted POSITIVE RankIC at 15-300s; "
        "dedup rho against the two admitted ofi_fbi spell carriers is "
        "the primary death channel."
    ),
    info_set="ts_ms, ofi_15s, total_bid_vol, total_ask_vol, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R18B brief watchlist pair 1: ofi_fbi ts_agree spell x "
        "plain agree spell at rho 0.844 -- differentiate the ts_agree "
        "carrier via the R16/R17 champion ltns lens weighting (the R17C "
        "ltns port patricided the plain spell at rho 0.9539)."
    ),
    compute=compute,
)
