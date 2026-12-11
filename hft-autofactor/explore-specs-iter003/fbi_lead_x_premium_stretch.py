"""Explore-lane prototype spec (iter-003 R10, family R10D).

fbi_lead_x_premium_stretch: 15s deep-lead gap emitted ONLY in the stretched
premium regime (|z_300(iopv_premium)| >= 1.5) -- reserve leadership decides how
the stretch resolves; sub-threshold rows exactly zero.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s lead/lag
EXT = 1.5  # sigma threshold for premium stretch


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
    """lead15 * 1[|zp| >= 1.5]; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    zp = _z(pl.col("iopv_premium"), W)
    stretch = (zp.abs() >= EXT).cast(pl.Float64)
    return part.select((lead15 * stretch).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_premium_stretch",
    mechanism=(
        "Who leads the resolution of a stretched gap: the 15s deep-lead "
        "factor emitted ONLY when the premium level is stretched beyond "
        "1.5 sigma (|z_300(iopv_premium)| >= 1.5), exactly zero otherwise. "
        "A stretched premium sits exactly where AP creation/redemption "
        "economics want to close it, so restoration arbitrage is queued but "
        "not yet executed; the open question is whether the gap snaps back or "
        "is validated and extended. The deep book's leadership provides the "
        "answer: reserves that started rebuilding one-sided 15s before the "
        "touch mark which way the committed interest is positioned. Round 9 "
        "admitted the analogous touch-concentration selector under stretch "
        "(iopv_premium_zext_x_touchconc_asym_z); this ports the directional "
        "role to the deep-leading layer, which leads the touch by 15-30s and "
        "so sees the resolution earlier. Value carries the lead sign; "
        "predicted POSITIVE RankIC (lead direction decides the stretch "
        "resolution) at 15-900s."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_premium",
    inspiration=(
        "iter-003 R10D family brief direction 5: deep-lead as the directional "
        "selector inside the |z_300(premium)| >= 1.5 stretch regime."
    ),
    compute=compute,
)
