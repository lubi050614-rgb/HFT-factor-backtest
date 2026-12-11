"""Explore-lane prototype spec (iter-003 R7, family R7B).

ofi_60s_vel_accel_div_15s: velocity-over-acceleration DOMINANCE ratio on the
60s order-flow imbalance. z(15s z-velocity) divided by (1 + |z(15s z-accel)|):
fires when the slow order-book-delta flow velocity is extreme but its
acceleration has faded -- a sustained flow regime whose intensification has
peaked, about to exhaust. (Substituted for lastgap_vel_accel_div_15s which
already exists.)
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
    """z(dz) / (1 + |z(d2z)|): velocity-dominance over faded acceleration.

    Denominator >= 1.0 so the ratio is bounded and never blows up; it is
    maximal when the velocity z is extreme while the acceleration z is near
    zero (curvature gone). Warm-up rows null.
    """
    z_e = _z(pl.col("ofi_60s"), W)
    dz_e = z_e - z_e.shift(LAG)
    d2z_e = dz_e - dz_e.shift(LAG)
    tmp = part.select(
        z_e.alias("_z"), dz_e.alias("_dz"), d2z_e.alias("_d2z")
    )
    tmp = tmp.select(
        _z(pl.col("_dz"), W).alias("_zdzz"),
        _z(pl.col("_d2z"), W).alias("_zd2zz"),
    )
    return tmp.select(
        (pl.col("_zdzz") / (1.0 + pl.col("_zd2zz").abs())).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="ofi_60s_vel_accel_div_15s",
    mechanism=(
        "Slow order-flow overextension vs its curvature fuel: the z of the "
        "15s z-velocity of ofi_60s divided by (1 + |z of its 15s "
        "z-acceleration|). ofi_60s (60s order-book-delta flow) is the "
        "standard horizon order-flow pressure measure. Its velocity (how "
        "fast the flow regime's z is changing) and its acceleration "
        "(whether that change is speeding up) define the pressure "
        "trajectory at the default accumulation horizon. When the velocity "
        "regime reads extreme but acceleration has faded toward zero "
        "(denominator ~1), the sustained flow thrust has lost its "
        "intensification -- the 60s book-delta pushed to an extreme "
        "velocity and then stopped accelerating, the signature of a "
        "peaked flow regime about to exhaust; when acceleration remains "
        "strong, the denominator grows and SHRINKS the ratio, demoting "
        "the still-fueled flows. Sign carried by velocity. Distinct from "
        "the admitted oir_vel_accel_div_15s (oir is touch tilt, ofi_60s "
        "is the slow 60s FLOW accumulation -- a different economic "
        "object measuring replenishment rather than touch imbalance) and "
        "from ofi_30s_vel_accel_div_15s (the 30s base is faster and "
        "noisier; the 60s base captures slower, more persistent flow "
        "regimes whose exhaustion dynamics differ)."
    ),
    info_set="ofi_60s",
    inspiration=(
        "iter-003 R7-B family brief: velocity/acceleration division on the "
        "ofi_60s base, substituted for lastgap_vel_accel_div_15s which "
        "already exists; the 60s flow is the canonical OFI horizon."
    ),
    compute=compute,
)
