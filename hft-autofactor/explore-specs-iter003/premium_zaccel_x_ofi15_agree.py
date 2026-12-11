"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_zaccel_x_ofi15_agree: flow-BACKED premium curvature -- the 15s
z-acceleration of z_300(iopv_premium) emitted ONLY when its sign agrees with
the concurrent fast book-delta flow regime z_300(ofi_15s), weighted by the
flow extremity.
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
    """d2z * |z_ofi15| * (sign(d2z) == sign(z_ofi15)); warm-up null."""
    z = _z(pl.col("iopv_premium"), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    zf = _z(pl.col("ofi_15s"), W)
    agree = (d2z.sign() == zf.sign()).cast(pl.Float64)
    return part.select((d2z * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_zaccel_x_ofi15_agree",
    mechanism=(
        "Flow-backed premium curvature: the 15s z-acceleration of "
        "z_300(iopv_premium), weighted by |z_300(ofi_15s)| and emitted "
        "ONLY when the curvature sign agrees with the fast book-delta "
        "flow sign. AP creation/redemption closure pushes the premium "
        "AGAINST the prevailing ETF book flow (creation sellers absorb "
        "bids, redemption buyers absorb offers), so premium curvature "
        "WITH the flow sign cannot be arbitrage closure -- it is demand "
        "actively repricing the ETF relative to a slow anchor. That is "
        "the displacement layer at work: flow programs widening the gap "
        "while the basket leg of the restoration trade is still being "
        "assembled. The value (carrying the acceleration sign) therefore "
        "predicts short-horizon CONTINUATION of the ETF displacement "
        "(positive RankIC of its own sign at 15-60s), with AP capacity "
        "restoring reversion toward 900s. Disagreement rows (curvature "
        "against flow -- the closure signature) are exactly zero. The "
        "flow conditioning keeps this clear of the round-5 lesson that "
        "PLAIN premium z-derivative templates are dead: the signal only "
        "exists on flow-confirmed rows."
    ),
    info_set="iopv_premium, ofi_15s",
    inspiration=(
        "iter-003 R8-B family brief directions 1+3: premium acceleration "
        "gated by order-flow direction -- curvature with flow backing is "
        "displacement, curvature against flow is closure."
    ),
    compute=compute,
)
