"""Explore-lane prototype spec (iter-003 R7D, family R7D).

fullbook_imb_zaccel_1p5sig_gate_15s: HARD TWO-SIDED 1.5sigma gate on the
full-book imbalance z-acceleration. The 15s z-acceleration (d2z) of
z_300(fullbook_imb) emitted ONLY when |z|>=1.5, zeroed below; weighted by
|z| within the gated regime.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity and acceleration


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid_vol - total_ask_vol) / (sum); null when denominator is 0."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z * |z| * (|z|>=1.5) on fullbook_imb; two-sided gate; warm-up null."""
    z = _z(_fullbook_imb(), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    gate = (z.abs() >= 1.5).cast(pl.Float64)
    return part.select((d2z * z.abs() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fullbook_imb_zaccel_1p5sig_gate_15s",
    mechanism=(
        "Threshold-gated full-book imbalance acceleration: the 15s "
        "z-acceleration of z_300(fullbook_imb), weighted by |z|, emitted "
        "ONLY when |z|>=1.5 (two-sided hard gate). Below 1.5sigma the row "
        "is zeroed. The full-book depth imbalance (total_bid_vol vs "
        "total_ask_vol across all levels) reads deeper positioning than "
        "the touch; its z-acceleration isolates whether the whole-book "
        "tilt is INTENSIFYING. The 1.5sigma gate ensures this fires only "
        "when the depth imbalance is genuinely stretched -- in normal "
        "depth regimes the same acceleration reflects routine passive "
        "rebalancing with no directional content. Round-6 established "
        "1.5sigma as the live threshold (3sigma too tight). Distinct from "
        "the oir variant: full-book acceleration gated on depth-book "
        "extremeness rather than touch extremeness -- a different "
        "economic substrate (passive depth commitment vs active quote "
        "management)."
    ),
    info_set="total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R7D family brief: 1.5sigma two-sided gate applied to the "
        "z-acceleration on fullbook_imb."
    ),
    compute=compute,
)
