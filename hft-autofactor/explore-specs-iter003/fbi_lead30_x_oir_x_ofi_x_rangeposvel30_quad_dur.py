"""Explore-lane prototype spec (iter-003 R15, family R15D).

fbi_lead30_x_oir_x_ofi_x_rangeposvel30_quad_dur: duration form of the
admitted DOUBLE-SLOW quad -- trailing-300s SHARE of rows where the 30s-lag
deep-lead gap, oir, ofi_15s and the 30s day-range-position velocity all
share the lead sign, signed by the current lead and weighted by |lead|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND gate-state share
VEL = 5      # 5 x 3s rows = 15s velocity lookback (base construction)
VEL30 = 10   # 10 x 3s rows = 30s range-position diff window
LEAD = 10    # 10 x 3s rows = 30s lead/lag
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
    """sign(lead30) x |lead30| x trailing share of slow-quad-agree rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrv30 = _z(_range_pos().diff(VEL30), W)        # 30s envelope-travel vel
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)      # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zof.sign())
        & (lead30.sign() == zrv30.sign())
    ).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * lead30.sign() * lead30.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_x_ofi_x_rangeposvel30_quad_dur",
    mechanism=(
        "Sustained double-slow propagation, duration form: the "
        "trailing-300s SHARE of rows where the admitted double-slow quad "
        "(30s-lag deep-lead gap gated on oir, ofi_15s and the 30s "
        "day-range-position velocity; R14 t 23.1) holds, signed by the "
        "current lead and weighted by |lead30|. Why IC magnitude "
        "survives dur-ification (round 14 floor law): the floor killed "
        "term_structure-LEG bases only; this is the lead30 base, whose "
        "touch-legged duration twin fbi_lead30_quad_dur_w_lead_abs kept "
        "|IC| 0.1412 -- the STRONGEST magnitude in the admitted "
        "negative-sign duration chain -- proving dur-ification of the "
        "slow-lag base preserves magnitude. The rangeposvel30 leg swaps "
        "coverage away from the touch-legged pincer cluster: a "
        "half-minute-old reserve program whose slow envelope travel has "
        "been quad-confirmed for minutes is the most executed, most "
        "crowded cell of the propagation chain, and continuation "
        "exhausts into reversion against the lead sign, matching every "
        "admitted dur-w-lead-abs factor. Predicted NEGATIVE RankIC at "
        "15-900s; warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R15D brief directions (c)+(e): duration on the "
        "non-term hybrid quads and lead30 x rangeposvel30 second "
        "generation -- the double-slow quad durified (flagged risky; "
        "magnitude argument from the lead30 duration precedent)."
    ),
    compute=compute,
)
