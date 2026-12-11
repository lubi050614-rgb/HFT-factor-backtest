"""Explore-lane prototype spec (iter-003 round 16, family R16A).

fbi_lead_premiumlevel_quad_spell_x_spreadz_abs: SPELL AGE x liquidity-state
composite -- the live length of the current unbroken premiumlevel quad-
agreement episode, signed by the lead and weighted by |lead15| AND by
|z_300(quoted_spread_ticks)|, composing the two live axes.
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
    """sign(lead) x |lead15| x |spread z| x current quad-agree spell."""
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
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (spell * lead15.sign() * lead15.abs() * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_spell_x_spreadz_abs",
    mechanism=(
        "Spell-age x spread-z composite on the premiumlevel quad base: "
        "the live length of the current unbroken four-layer premium-"
        "LEVEL agreement episode, signed by the lead and weighted by "
        "|lead15| and by |z_300(quoted_spread_ticks)|. This composes "
        "the two LIVE axes on this lineage: duration/spell substrates "
        "beat instantaneous products on this gate, and spread-z is the "
        "ONLY weighting axis that keeps strengthening OOS (the admitted "
        "share-form dur x spread-z composite was the R15 retention "
        "champion at ret 1.84). A minutes-long backed-extension regime "
        "whose coherence is actively lengthening while the spread state "
        "is UNUSUAL is non-routine: wide quotes make holding the "
        "stretched gap adverse-selection-expensive, tight quotes mark "
        "urgency to trade through it, so the exhaustion/reversion "
        "against the lead sign should sharpen. Predicted NEGATIVE "
        "RankIC at 15-900s; zero outside an active spell, warm-up null. "
        "Dedup rho against the spread-z share parent is the death "
        "channel."
    ),
    info_set=(
        "ts_ms, oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R16A brief direction 1: spell-age form of the "
        "premiumlevel quad_dur gate composed with the live spread-z "
        "weighting axis."
    ),
    compute=compute,
)
