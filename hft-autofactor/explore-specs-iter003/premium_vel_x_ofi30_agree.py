"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_vel_x_ofi30_agree: premium velocity gated by MID-SPEED book-delta
flow -- z_300(iopv_velocity) weighted by |z_300(ofi_30s)|, emitted ONLY when
the two share sign. Zero on disagreement.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """zv * |z_ofi30| * (sign(zv) == sign(z_ofi30)); warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zf = _z(pl.col("ofi_30s"), W)
    agree = (zv.sign() == zf.sign()).cast(pl.Float64)
    return part.select((zv * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_ofi30_agree",
    mechanism=(
        "Mid-speed flow-backed premium displacement: "
        "z_300(iopv_velocity) scaled by |z_300(ofi_30s)| and emitted ONLY "
        "when the two share sign. The 30s book-delta flow sits between "
        "the admitted 15s conditioner (freshest, flicker-prone flow) and "
        "the slow 60s lens: agreement at this speed selects "
        "order-repositioning pressure that has survived a full quote "
        "cycle, yet still front-runs AP basket execution. A premium "
        "displacement backed by such committed flow continues at 15-60s "
        "before creation/redemption supply absorbs it. Value carries the "
        "velocity sign (predicted positive short-horizon RankIC); "
        "disagreement rows are exactly zero. Together with the 15s/60s "
        "siblings this maps the conditioner-speed response surface of "
        "the agree gate."
    ),
    info_set="iopv_velocity, ofi_30s",
    inspiration=(
        "iter-003 R9A family brief direction 5: test the mid-speed flow "
        "conditioner inside the round-8 agree gate (ofi_15s admitted, "
        "ofi_30s untested)."
    ),
    compute=compute,
)
