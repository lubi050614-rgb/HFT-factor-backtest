"""Explore-lane prototype spec (iter-003 round 16, family R16A).

fbi_lead_premiumlevel_quad_spell_w_oir_abs: SPELL AGE conviction-weight
variant -- the live length of the current unbroken premiumlevel quad-
agreement episode, signed by the lead (equal to the oir sign under the
gate) and weighted by |z_300(oir)|, the touch-leg conviction.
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
    """sign(lead) x |z_300(oir)| x current unbroken quad-agree spell."""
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
    return part.select((spell * lead15.sign() * zo.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_spell_w_oir_abs",
    mechanism=(
        "Conviction-weight variant of the premiumlevel quad spell age: "
        "the number of consecutive 3s rows the four-layer premium-LEVEL "
        "agreement (lead sign shared by oir, ofi_15s and z_300(iopv_"
        "premium)) has held without interruption right now, weighted by "
        "|z_300(oir)| instead of |lead15|. Under the exact quad gate "
        "every agreeing row has all four signs equal, so signing by the "
        "lead or by oir is the SAME sign axis -- the live degree of "
        "freedom is the belief weight: this variant clocks the spell by "
        "how extreme the resting touch regime is while the backed-"
        "extension persists, rather than by the lead-gap velocity z. A "
        "lengthening four-layer coherence under a strongly tilted touch "
        "regime is the most committed form of the exhaustion setup. "
        "Predicted NEGATIVE RankIC at 15-900s (negative-sign premiumlevel "
        "dur lineage: entrenched coherence exhausts into reversion "
        "against the lead sign); zero outside an active spell, warm-up "
        "null. Dedup rho against the share-form parent and the |lead|-"
        "weighted spell sibling is the primary death channel."
    ),
    info_set=(
        "ts_ms, oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium"
    ),
    inspiration=(
        "iter-003 R16A brief direction 1: sign-by-lead vs sign-by-oir / "
        "w_lead_abs vs w_oir_abs variant scan on the premiumlevel quad "
        "spell -- under the exact gate the sign axis collapses, leaving "
        "the oir-conviction weight as the distinct variant."
    ),
    compute=compute,
)
