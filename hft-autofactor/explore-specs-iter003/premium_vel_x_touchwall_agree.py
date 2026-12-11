"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_vel_x_touchwall_agree: premium velocity under an unusually thick touch
wall on the SUPPORTING side (bid wall under rising premium, ask wall over
falling premium).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
WALL_Z = 1.0  # sigma threshold for an unusually thick touch wall


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """zv * z-wall(strength) gated on wall z >= 1.0; warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zb = _z(pl.col("bid1_qty").cast(pl.Float64), W)
    za = _z(pl.col("ask1_qty").cast(pl.Float64), W)
    wall_z = pl.when(zv >= 0.0).then(zb).otherwise(za)
    wall = (wall_z >= WALL_Z).cast(pl.Float64)
    return part.select((zv * wall_z * wall).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_touchwall_agree",
    mechanism=(
        "Premium displacement defended by a touch wall: z_300(iopv_velocity) "
        "scaled by the supporting side's touch-queue z -- bid1_qty z when "
        "the premium is rising, ask1_qty z when it is falling -- emitted "
        "ONLY when that wall is unusually thick (z >= 1). A fat queue at "
        "the very level the displacement must trade through is a committed "
        "defense: resting size at the touch is the costliest to maintain "
        "(first in line, most exposed), so a thick supporting wall signals "
        "traders willing to hold the executable level while the gap moves "
        "away from parity. Opposing restorers must first chew through the "
        "wall, which buys the displacement time to continue at 15-300s; "
        "thin-wall episodes let AP creation/redemption impact pass "
        "straight through and are exactly zero here. Distinct from round "
        "8's touch_wall_x_ti_60s (flow into a COMBINED two-sided cushion "
        "reverts): this wall is ONE-SIDED, selected by the premium "
        "velocity's direction, and it amplifies rather than opposes the "
        "driving force."
    ),
    info_set="iopv_velocity, bid1_qty, ask1_qty",
    inspiration=(
        "iter-003 R9B direction 9: premium velocity conditioned on a "
        "supporting-side touch wall (displayed commitment at the "
        "executable level)."
    ),
    compute=compute,
)
