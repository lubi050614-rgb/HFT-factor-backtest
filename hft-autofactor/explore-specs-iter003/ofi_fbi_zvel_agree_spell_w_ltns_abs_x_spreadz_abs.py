"""Explore-lane prototype spec (iter-003 R18, family R18D).

ofi_fbi_zvel_agree_spell_w_ltns_abs_x_spreadz_abs: the R17-admitted ltns-
weighted executed-flow spell carrier crossed with the ret-enhancement axis --
spell age x block-flow lens x spread-z triple composition.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
LAG = 5            # 5 x 3s rows = 15s velocity lookback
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
    """sign(ofi vel) x spell age x |ltns z| x |spread z|."""
    zf = _z(pl.col("ofi_15s"), W)
    zb = _z(_fullbook_imb(), W)
    vf = zf - zf.shift(LAG)   # aggressor-flow z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vf.sign() == vb.sign()).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (spell * vf.sign() * zl.abs() * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="ofi_fbi_zvel_agree_spell_w_ltns_abs_x_spreadz_abs",
    mechanism=(
        "Spell age x block-flow lens x ret axis on the weakest-memory "
        "coherence base: the admitted ofi_fbi_zvel_agree_spell_w_ltns_"
        "abs (live length of the CURRENT unbroken ofi_15s-vs-full-book "
        "z-velocity agreement episode, signed by the flow velocity, "
        "weighted by |z_300(large_trade_net_share_60s)| -- R17 "
        "admission at rho 0.9539 replacement of the w_ofi sibling) "
        "further multiplied by |z_300(quoted_spread_ticks)|. The "
        "spreadz axis is the consistent OOS enhancer (ret 1.16-1.84 "
        "on composite lineages; the oir_fbi spell x spreadz cousin "
        "was the R16 admission at ret 1.50), and the ltns lens is the "
        "R16 champion trade-behavior coordinate -- composing them "
        "asks whether the spell's intermittent conviction survives "
        "BOTH liquidity-side conditions at once: a taker/reserve "
        "coherence actively lengthening while block flow is stretched "
        "AND quoting costs are non-routine is institutional "
        "conviction arriving with the coherence exactly when holding "
        "the opposite side is most expensive. Triple-product sparsity "
        "is the cost of that precision. Split: train 55d / OOS 10d + "
        "1d embargo, purged day-blocked walk-forward. Criteria: "
        "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup |Spearman|"
        "<=0.85. Predicted POSITIVE RankIC at 15-300s; dedup vs the "
        "ltns-weight parent, the w_spreadz sibling of the oir_fbi "
        "branch, and the floor on the triple product are the death "
        "channels. Warm-up null, exact zero outside active episodes."
    ),
    info_set=(
        "ts_ms, ofi_15s, total_bid_vol, total_ask_vol, "
        "large_trade_net_share_60s, quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R18D brief direction 8: spell-lens carrier + ret "
        "axis -- the R17-admitted spell_w_ltns (rho 0.9539 "
        "replacement) crossed with spread-z."
    ),
    compute=compute,
)
