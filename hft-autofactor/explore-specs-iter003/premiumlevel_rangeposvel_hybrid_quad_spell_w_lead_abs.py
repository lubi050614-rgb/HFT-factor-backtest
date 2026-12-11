"""Explore-lane prototype spec (iter-003 round 16, family R16A).

premiumlevel_rangeposvel_hybrid_quad_spell_w_lead_abs: EXPLORATORY spell
form of the premiumlevel x rangeposvel HYBRID quad gate -- the live length
of the current unbroken four-layer hybrid agreement episode, signed by the
lead and weighted by |lead15|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
VEL = 5            # 5 x 3s rows = 15s velocity lookback / range-pos diff
LEAD = 5           # 5 x 3s rows = 15s lead/lag
EPS = 1e-12        # below this day-range the position is undefined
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
    """sign(lead) x |lead15| x current unbroken hybrid quad-agree spell."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)           # premium LEVEL (state)
    zrv = _z(_range_pos().diff(VEL), W)          # envelope-travel VELOCITY
    leg = zp + zrv                               # level x velocity cross
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    g = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == leg.sign())
    ).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select((spell * lead15.sign() * lead15.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premiumlevel_rangeposvel_hybrid_quad_spell_w_lead_abs",
    mechanism=(
        "EXPLORATORY spell-age form of the hybrid quad gate: the number "
        "of consecutive 3s rows the 15s deep-lead gap sign has been "
        "shared by oir, ofi_15s AND the hybrid fourth leg (SUM of "
        "z_300(iopv_premium) and the day-range-position velocity z) "
        "WITHOUT INTERRUPTION right now, signed by the lead and "
        "weighted by |lead15|; zero outside an active spell; warm-up "
        "null. The instantaneous hybrid quad was admitted at t 21.08 "
        "(it replaced the plain premiumlevel quad), but every duration "
        "member of the fbi_lead quad lineage runs NEGATIVE: the "
        "instantaneous form catches fresh displacement, while a "
        "sustained backed-extension spell is entrenched coherence that "
        "exhausts into reversion against the lead sign. The hybrid leg "
        "adds a fast travel axis to the slow premium level, making the "
        "gate's episodes shorter and more intermittent than the pure "
        "level gate -- exactly the memory profile where spell-vs-share "
        "increments diverge most. Predicted NEGATIVE RankIC at "
        "15-900s; dedup rho against the premiumlevel quad spell family "
        "is the primary death channel."
    ),
    info_set=(
        "ts_ms, oir, ofi_15s, total_bid_vol, total_ask_vol, "
        "iopv_premium, mid_px"
    ),
    inspiration=(
        "iter-003 R16A brief direction 6 (exploratory, one spec): "
        "rangeposvel / hybrid quad spell form -- the R15-admitted "
        "premiumlevel x rangeposvel hybrid quad gate in live spell-age "
        "form."
    ),
    compute=compute,
)
