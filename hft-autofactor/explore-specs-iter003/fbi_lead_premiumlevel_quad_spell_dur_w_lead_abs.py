"""Explore-lane prototype spec (iter-003 R15, family R15A).

fbi_lead_premiumlevel_quad_spell_dur_w_lead_abs: duration FORM scan --
instead of the trailing SHARE of agreement rows, the length of the CURRENT
unbroken spell of premiumlevel quad agreement (row-counted, no ts signal),
signed by the lead and weighted by |lead|; zero outside an active spell.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s lead/lag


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
    """sign(lead) x |lead| x current unbroken premiumlevel quad-agree spell."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zp.sign())
    ).fill_null(False)
    g = agree.cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    grp = starts.cum_sum()                     # episode id, causal
    spell_len = g.cum_sum().over(grp)          # rows into current spell
    spell = pl.when(agree).then(spell_len).otherwise(pl.lit(0.0))
    return part.select((spell * lead15.sign() * lead15.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_spell_dur_w_lead_abs",
    mechanism=(
        "Duration FORM scan, episode/spell cell: the length of the "
        "CURRENT unbroken spell of rows over which the premiumlevel "
        "quad agreement (lead sign shared by oir, ofi_15s and "
        "z_300(iopv_premium)) has held without a single break, signed "
        "by the lead and weighted by |lead15|; zero outside an active "
        "spell. The admitted trailing-share twin mixes fresh spells "
        "with stale ones and intermittent agreement with continuous "
        "agreement; the live spell age is the first-passage duration "
        "SINCE the backed-extension coherence began. On the slow level "
        "gate a spell actively lengthening row by row is the regime "
        "being re-posted right now -- each additional unbroken snapshot "
        "is another moment reserves, regime, flow and the stretched gap "
        "all still lean the same way -- and the negative-sign dur "
        "lineage says such entrenched coherence exhausts into "
        "reversion against the lead sign; a broken spell resets to "
        "zero exactly when the structure breaks. Predicted NEGATIVE "
        "RankIC at 15-900s; conflict rows exact zero. Dedup rho "
        "against the admitted share-form parent is the primary death "
        "channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium"
    ),
    inspiration=(
        "iter-003 R15A brief direction (b): duration window/form scan "
        "on the premiumlevel quad_dur base -- episode/spell form "
        "(current unbroken agreement length instead of trailing share)."
    ),
    compute=compute,
)
