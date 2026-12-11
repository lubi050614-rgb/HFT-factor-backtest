"""Explore-lane prototype spec (iter-003 R7D, family R7D).

oir_vel_accel_div_2p5sig_gate_15s: HARD TWO-SIDED 2.5sigma gate on the
touch-imbalance exhaustion ratio. The velocity-over-acceleration ratio
z(dz)/(1+|z(d2z)|) of z_300(oir) emitted ONLY when the BASE |z|>=2.5,
zeroed below; no extra |z| multiplier (the ratio carries the magnitude).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 300s trailing z window
LAG = 5  # 15s lookback for velocity and acceleration


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(z(dz)/(1+|z(d2z)|)) * (|z|>=2.5) on oir; two-sided gate; warm-up null.

    The gate is on the BASE z extremeness (z_300(oir)), not on the ratio:
    the ratio already carries the velocity magnitude via its numerator.
    Rows below 2.5sigma are exactly zeroed.
    """
    z_e = _z(pl.col("oir"), W)
    dz_e = z_e - z_e.shift(LAG)
    d2z_e = dz_e - dz_e.shift(LAG)
    tmp = part.select(
        z_e.alias("_z"),
        dz_e.alias("_dz"),
        d2z_e.alias("_d2z"),
    )
    tmp = tmp.select(
        pl.col("_z"),
        _z(pl.col("_dz"), W).alias("_zdzz"),
        _z(pl.col("_d2z"), W).alias("_zd2zz"),
    )
    gate = (pl.col("_z").abs() >= 2.5).cast(pl.Float64)
    ratio = pl.col("_zdzz") / (1.0 + pl.col("_zd2zz").abs())
    return tmp.select((ratio * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_vel_accel_div_2p5sig_gate_15s",
    mechanism=(
        "Threshold-gated touch-imbalance exhaustion: the velocity-over-"
        "acceleration ratio z(dz)/(1+|z(d2z)|) of z_300(oir), emitted ONLY "
        "when the base |z_300(oir)|>=2.5 (a two-sided hard gate on the "
        "regime extremeness). The ratio is large when the touch-rebuild "
        "velocity is extreme but its acceleration has faded (an "
        "overextended thrust about to exhaust); the 2.5sigma gate restricts "
        "this exhaustion read to genuinely extreme touch regimes. Round-6's "
        "threshold sweep found 1.5sigma two-sided gates live and 3sigma "
        "too tight (kills the sample); 2.5sigma probes the MIDDLE for the "
        "ratio form specifically. The exhaustion ratio is a subtler signal "
        "than raw acceleration (it requires velocity AND faded-acceleration "
        "to co-occur), so it may benefit from a TIGHTER gate than the "
        "1.5sigma that works for acceleration: a deeper-extreme regime is "
        "more likely to produce a genuine exhaustion (enough directional "
        "fuel built up to matter) rather than a velocity blip in a "
        "moderate regime. Distinct from oir_vel_accel_div_decay_15s "
        "(soft decay weighting): this is a hard binary cut at 2.5sigma."
    ),
    info_set="oir",
    inspiration=(
        "iter-003 R7D family brief: 2.5sigma gate on the exhaustion ratio "
        "on oir; tests whether a tighter-than-1.5sigma gate helps the div "
        "form specifically, given round-6 found 1.5sigma live and 3sigma "
        "dead."
    ),
    compute=compute,
)
