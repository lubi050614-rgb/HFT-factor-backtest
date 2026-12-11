"""Explore-lane prototype spec (iter-003 R10, family R10A).

premium_momentum_x_oir_x_ofi_triple: dual-flow-confirmed premium momentum --
the 60s sign-persistence momentum of z_300(iopv_velocity) gated by BOTH
z_300(oir) and z_300(ofi_15s) agreeing. Upgrade of the admitted
premium_momentum_x_oir_agree.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
M = 20   # 20 x 3s rows = 60s momentum window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """mom * |z_oir| * |z_ofi15| gated on all three sharing sign; warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    mom = (zv * zv.abs()).rolling_mean(window_size=M, min_samples=M)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = ((mom.sign() == zo.sign()) & (mom.sign() == zf.sign())).cast(pl.Float64)
    return part.select((mom * zo.abs() * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_momentum_x_oir_x_ofi_triple",
    mechanism=(
        "Dual-flow-confirmed premium momentum: the 60s sign-persistence "
        "momentum of z_300(iopv_velocity), emitted ONLY when z_300(oir) AND "
        "z_300(ofi_15s) both agree with the momentum sign, weighted by the "
        "product of the two flow extremities. Round 9 admitted the parent "
        "premium_momentum_x_oir_agree (+0.1630 at 15s); the fast book-delta "
        "leg is the same second leg that produced the admitted "
        "premium_vel_x_ofi15_x_oir_double_agree (+0.1787) on the velocity "
        "base, here ported to the persistence base. A minute-long premium "
        "drift with the quoting regime AND the fastest order-flow lens both "
        "pointing the same way is the highest-conviction continuation cell "
        "of the momentum family -- the program, its quoting environment and "
        "its fresh aggressor flow all coherent. Rows failing either gate are "
        "exactly zero; the value carries the momentum sign, predicted "
        "positive RankIC at 15-300s."
    ),
    info_set="iopv_velocity, oir, ofi_15s",
    inspiration=(
        "iter-003 R10A family brief direction 9: dual-flow-gate upgrade of "
        "the admitted premium_momentum_x_oir_agree; recipe of the admitted "
        "premium_vel_x_ofi15_x_oir_double_agree on the momentum base."
    ),
    compute=compute,
)
