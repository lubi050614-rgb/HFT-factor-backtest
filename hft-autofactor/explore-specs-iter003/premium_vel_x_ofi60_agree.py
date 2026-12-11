"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_vel_x_ofi60_agree: premium velocity gated by SLOW book-delta flow --
z_300(iopv_velocity) weighted by |z_300(ofi_60s)|, emitted ONLY when the two
share sign. Zero on disagreement.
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
    """zv * |z_ofi60| * (sign(zv) == sign(z_ofi60)); warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zf = _z(pl.col("ofi_60s"), W)
    agree = (zv.sign() == zf.sign()).cast(pl.Float64)
    return part.select((zv * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_ofi60_agree",
    mechanism=(
        "Slow flow-backed premium displacement: z_300(iopv_velocity) "
        "scaled by |z_300(ofi_60s)| and emitted ONLY when the two share "
        "sign. Minute-scale order-flow agreement marks a displacement "
        "backed by sustained book repositioning rather than a flicker "
        "burst -- the kind of persistent pressure AP programs answer "
        "with deliberate basket assembly, so the ETF-vs-NAV gap keeps "
        "moving until that supply lands. Value carries the velocity "
        "sign (predicted continuation at 15-300s, decaying toward 900s "
        "as creation/redemption capacity catches up); disagreement rows "
        "are exactly zero. Distinct from the dead "
        "premium_vel_x_ti60_agree (executed-aggressor 60s lens): this "
        "conditions on QUOTE-side book deltas, not trades, probing "
        "whether the slow layer of the flow side is alive where the "
        "slow aggressor layer collapsed."
    ),
    info_set="iopv_velocity, ofi_60s",
    inspiration=(
        "iter-003 R9A family brief direction 6: complete the "
        "conditioner-speed sweep of the agree gate on the order-flow "
        "side (15s admitted in R8; 30s/60s tested this round)."
    ),
    compute=compute,
)
