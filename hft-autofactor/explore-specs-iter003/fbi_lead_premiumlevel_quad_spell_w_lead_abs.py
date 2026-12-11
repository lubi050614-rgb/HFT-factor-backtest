"""Explore-lane prototype spec (iter-003 round 16, family R16A).

fbi_lead_premiumlevel_quad_spell_w_lead_abs: SPELL AGE rebuild -- the live
length of the CURRENT unbroken premiumlevel quad-agreement episode, signed
by the lead and weighted by |lead15|; zero outside an active spell.
Rebuild of the R15A spec that died to the inline-over() polars trap, now
using the proven cum_max(ts_ms) recipe.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
VEL = 5            # 5 x 3s rows = 15s velocity lookback
LEAD = 5           # 5 x 3s rows = 15s lead/lag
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
    """sign(lead) x |lead15| x current unbroken premiumlevel quad-agree spell."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    g = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zp.sign())
    ).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select((spell * lead15.sign() * lead15.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_spell_w_lead_abs",
    mechanism=(
        "Rebuild of the implementation-bug death, NOT an economic death: "
        "the R15A spell port of the premiumlevel quad gate died to the "
        "inline-over() polars trap (constant zero panel), while the same "
        "spell-age idea on another carrier won the round. This rebuilds "
        "it with the proven cum_max(ts_ms) recipe: the number of "
        "consecutive 3s rows the premiumlevel quad agreement (15s deep-"
        "lead gap sign shared by the oir regime, the ofi_15s flow and "
        "z_300(iopv_premium)) has held WITHOUT INTERRUPTION right now, "
        "signed by the lead and weighted by |lead15|; zero outside an "
        "active spell; warm-up null. The admitted trailing-share parent "
        "mixes fresh spells with stale ones; the live spell age is the "
        "first-passage duration SINCE the backed-extension coherence "
        "began. The gate fires only intermittently (~7% of rows), the "
        "condition under which spell-vs-share increments diverge most. "
        "The premiumlevel dur lineage is NEGATIVE: a four-layer backed-"
        "extension regime actively lengthening row by row is entrenched "
        "coherence that exhausts into reversion against the lead sign. "
        "Predicted NEGATIVE RankIC at 15-900s. Dedup rho against the "
        "admitted share-form parent is the primary death channel."
    ),
    info_set=(
        "ts_ms, oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium"
    ),
    inspiration=(
        "iter-003 R16A brief direction 1 (HIGH PRIORITY): rebuild the "
        "R15A fbi_lead_premiumlevel_quad_spell_dur_w_lead_abs with the "
        "safe ts_ms spell recipe proven by the R15 champion "
        "oir_fbi_zvel_agree_spell_w_oir_abs."
    ),
    compute=compute,
)
