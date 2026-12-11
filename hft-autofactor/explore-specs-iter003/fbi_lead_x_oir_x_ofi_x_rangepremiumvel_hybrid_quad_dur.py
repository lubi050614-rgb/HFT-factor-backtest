"""Explore-lane prototype spec (iter-003 R15, family R15D).

fbi_lead_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad_dur: duration form of the
admitted hybrid anchor-plus-arbitrage quad -- trailing-300s SHARE of rows
where the 15s deep-lead gap, oir, ofi_15s and the rangepremiumvel hybrid leg
all share the lead sign, signed by the current lead and weighted by |lead|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND gate-state share
VEL = 5      # 5 x 3s rows = 15s velocity lookback / range-pos diff
LEAD = 5     # 5 x 3s rows = 15s lead/lag
EPS = 1e-12  # below this day-range the position is undefined (flat day)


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


def _range_pos() -> pl.Expr:
    """Position of mid within the causal intraday high-low range, [0,1]."""
    mid = pl.col("mid_px")
    hi = mid.cum_max()
    lo = mid.cum_min()
    rng = hi - lo
    return (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(lead15) x |lead15| x trailing share of hybrid-quad-agree rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv = _z(_range_pos().diff(VEL), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    leg = zrv + zpv                                # anchor + arbitrage hybrid
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)      # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == leg.sign())
    ).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * lead15.sign() * lead15.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad_dur",
    mechanism=(
        "Sustained double-confirmed displacement, duration form: the "
        "trailing-300s SHARE of rows where the admitted hybrid quad "
        "(15s deep-lead gap gated on oir, ofi_15s and the SUM of "
        "day-range-position velocity z plus premium velocity z as one "
        "leg; R14 t 22.0) holds, signed by the current lead and weighted "
        "by |lead|. Why IC magnitude survives dur-ification here (round "
        "14 floor law): the floor killed term_structure-LEG bases, whose "
        "durified agreement collapses to |IC| ~0.01; this base is NOT "
        "the term leg -- its leg carries the premium component, and the "
        "admitted premiumlevel / lead30 quad durations (|IC| 0.09-0.14, "
        "negative-sign chain) prove dur-ification of premium-augmented "
        "and lead-based quad bases preserves magnitude. Minutes of "
        "unbroken four-layer coherence with BOTH a technical and a "
        "fundamental expression isolate the most crowded late-stage "
        "episodes of the propagation chain, and the entire admitted "
        "dur-w-lead-abs lineage realizes NEGATIVE RankIC (continuation "
        "exhausting into reversion against the lead sign). Predicted "
        "NEGATIVE RankIC at 15-300s; warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px, iopv_velocity",
    inspiration=(
        "iter-003 R15D brief direction (c): duration on the non-term "
        "hybrid quads -- the rangepremiumvel hybrid quad durified "
        "(flagged risky; magnitude argument from the premiumlevel/lead30 "
        "duration precedents)."
    ),
    compute=compute,
)
