"""Explore-lane prototype spec (iter-003 R15, family R15A).

fbi_lead_premiumlevel_quad_dur_600s_w_lead_abs: duration WINDOW scan --
the admitted premiumlevel quad duration with the trailing-share window
lengthened from 300s (100 rows) to 600s (200 rows): the slowest share
reading of the backed-extension regime.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
SHARE = 200  # 200 x 3s rows = 600s trailing gate-state share window
VEL = 5      # 5 x 3s rows = 15s velocity lookback
LEAD = 5     # 5 x 3s rows = 15s lead/lag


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
    """sign(lead) x |lead| x trailing-600s premiumlevel quad-agree share."""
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
    ).fill_null(False).cast(pl.Float64)
    share = agree.rolling_mean(window_size=SHARE, min_samples=SHARE)
    return part.select((share * lead15.sign() * lead15.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_dur_600s_w_lead_abs",
    mechanism=(
        "Duration window scan, SLOW cell: the admitted premiumlevel "
        "duration base (trailing SHARE of rows where the 15s deep-lead "
        "gap sign is shared by oir, ofi_15s and z_300(iopv_premium), "
        "signed by the lead and weighted by |lead15|; R14 negative-sign "
        "champion at -0.1177@15s) with the share window lengthened from "
        "100 rows (300s) to 200 rows (600s) while all z-scores keep the "
        "300s normalization. The premium LEVEL leg is the slowest "
        "premium axis and its natural integration horizon is minutes: "
        "ten minutes of majority four-layer coherence is the most "
        "structural backed-extension state measurable -- reserves "
        "persistently ahead while the gap stays stretched the same way "
        "-- and the negative-sign dur lineage says such entrenched "
        "extension exhausts into reversion against the lead sign. The "
        "long window also targets the 300-900s horizons the 300s share "
        "underweights. Predicted NEGATIVE RankIC at 15-900s; warm-up "
        "null, never zero-filled. Dedup rho against the admitted 300s "
        "parent is the primary death channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium"
    ),
    inspiration=(
        "iter-003 R15A brief direction (b): duration window/form scan "
        "on the premiumlevel quad_dur base -- 600s trailing-share cell."
    ),
    compute=compute,
)
