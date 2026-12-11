"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_zaccel_x_oir_agree: flow-BACKED premium curvature under the strongest
conditioner -- the 15s z-acceleration of z_300(iopv_premium) emitted ONLY
when its sign agrees with z_300(oir), weighted by the book-state extremity.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing z window
LAG = 5   # 5 x 3s rows = 15s lookback for velocity and acceleration


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z * |z_oir| * (sign(d2z) == sign(z_oir)); warm-up null."""
    z = _z(pl.col("iopv_premium"), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    zg = _z(pl.col("oir"), W)
    agree = (d2z.sign() == zg.sign()).cast(pl.Float64)
    return part.select((d2z * zg.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_zaccel_x_oir_agree",
    mechanism=(
        "Flow-backed premium curvature under the strongest conditioner: "
        "the 15s z-acceleration of z_300(iopv_premium), weighted by "
        "|z_300(oir)| and emitted ONLY when the curvature sign agrees "
        "with the book-imbalance sign. AP creation/redemption closure "
        "pushes the premium AGAINST the prevailing ETF book, so premium "
        "curvature WITH the book sign cannot be arbitrage absorption -- "
        "it is demand actively repricing the ETF against a slow anchor, "
        "the displacement layer still intensifying while the basket leg "
        "is being assembled. This upgrades the admitted "
        "premium_zaccel_x_ofi15_agree (fast book-delta conditioner, "
        "+0.049 at 30s) to z_300(oir), the conditioner that produced the "
        "round-8 champion premium_vel_x_oir_agree. Value carries the "
        "acceleration sign (predicted continuation at 15-60s); "
        "disagreement rows are exactly zero."
    ),
    info_set="iopv_premium, oir",
    inspiration=(
        "iter-003 R9A family brief direction 4: extend the admitted "
        "premium z-acceleration agree gate from the fast ofi_15s "
        "conditioner to the champion-level oir conditioner."
    ),
    compute=compute,
)
