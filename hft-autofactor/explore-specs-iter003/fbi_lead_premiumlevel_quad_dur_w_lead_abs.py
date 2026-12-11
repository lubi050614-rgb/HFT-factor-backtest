"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead_premiumlevel_quad_dur_w_lead_abs: duration analog of the admitted
premiumlevel quad -- trailing share of rows where the full four-layer
premium-LEVEL agreement holds, signed by the lead and weighted by |lead15|
(the slow level leg burning as a sustained backed-extension regime).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window AND gate-state share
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
    """sign(lead) x |lead| x trailing share of premiumlevel quad-agree rows."""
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
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * lead15.sign() * lead15.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_dur_w_lead_abs",
    mechanism=(
        "Sustained backed-extension of a stretched gap: the duration analog "
        "of the admitted fbi_lead x oir x ofi x premiumlevel quad (R13, "
        "t 14.4) -- trailing-300s SHARE of rows where the 15s deep-lead "
        "gap sign is simultaneously shared by the oir regime, the "
        "ofi_15s flow and the premium LEVEL z_300(iopv_premium), signed "
        "by the lead and weighted by |lead15|. The level leg is the "
        "slowest premium axis: a gap stretched in the lead direction is "
        "built and absorbed over minutes by AP creation/redemption, so a "
        "sustained four-layer backed-extension regime -- reserves "
        "persistently ahead while the gap stays stretched the same way -- "
        "should burn longer and carry more continuation conviction than "
        "any pulse. Duration substrate on a freshly-admitted gate is the "
        "project's most reliable upgrade path. Predicted positive RankIC "
        "at 15-900s in the lead direction; warm-up null, never "
        "zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium"
    ),
    inspiration=(
        "iter-003 R14B brief direction (a): duration forms of the "
        "premium quad bases -- trailing share of the full quad agreement "
        "on the admitted premiumlevel quad, where the slow level leg "
        "makes the duration form the natural carrier."
    ),
    compute=compute,
)
