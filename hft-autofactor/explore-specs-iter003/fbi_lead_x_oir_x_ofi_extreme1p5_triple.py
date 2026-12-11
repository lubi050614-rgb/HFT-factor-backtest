"""Explore-lane prototype spec (iter-003 R11, family R11A).

fbi_lead_x_oir_x_ofi_extreme1p5_triple: extreme-conviction subset of the
admitted champion fbi_lead_x_oir_x_ofi_triple -- sign agreement PLUS both
flow regimes required to be extreme (|z_300(oir)| >= 1.5 AND
|z_300(ofi_15s)| >= 1.5).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s lead/lag
EXT = 1.5  # extremity threshold (in z units) for BOTH flow regimes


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
    """champion triple further gated on BOTH |z| >= 1.5; else exact 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (zo.abs() >= EXT)
        & (zof.abs() >= EXT)
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_extreme1p5_triple",
    mechanism=(
        "Extreme-conviction subset of the champion triple: the admitted "
        "fbi_lead_x_oir_x_ofi_triple (15s lead gated on oir regime and "
        "ofi_15s flow sharing the gap sign) further restricted to rows "
        "where BOTH flow regimes are extreme -- |z_300(oir)| >= 1.5 AND "
        "|z_300(ofi_15s)| >= 1.5 -- else exactly zero. The claim is "
        "that agreement between merely MODERATE regimes is cheap and "
        "common, while a lead corroborated under two simultaneously "
        "tilted flow regimes marks rare full-stack conviction episodes "
        "whose continuation is most reliable. The extremity gate trades "
        "coverage for per-row strength; predicted positive RankIC at "
        "15-60s, preserving the parent's sign on a far sparser subset."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R11A brief direction 6: extremity-weighted form of the "
        "admitted fbi_lead_x_oir_x_ofi_triple (+0.1184, highest OOS t in "
        "the project); 1.5-sigma threshold per the round-6 lesson."
    ),
    compute=compute,
)
