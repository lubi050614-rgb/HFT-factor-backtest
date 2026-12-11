"""Explore-lane prototype spec (iter-003 R10, family R10A).

premium_vel_x_touchwall_x_oir_agree: premium velocity gated by a supporting-
side touch wall (z >= 1) AND oir regime agreement -- developing the
single-horizon watchlist touchwall factor into multi-horizon form by adding
the slow regime leg.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
WALL_Z = 1.0  # sigma threshold for an unusually thick touch wall


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """zv * wall_z * |z_oir| gated on wall z >= 1 AND oir agree; warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zb = _z(pl.col("bid1_qty").cast(pl.Float64), W)
    za = _z(pl.col("ask1_qty").cast(pl.Float64), W)
    wall_z = pl.when(zv >= 0.0).then(zb).otherwise(za)
    wall = (wall_z >= WALL_Z).cast(pl.Float64)
    zo = _z(pl.col("oir"), W)
    agree = (zv.sign() == zo.sign()).cast(pl.Float64)
    return part.select((zv * wall_z * zo.abs() * wall * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_touchwall_x_oir_agree",
    mechanism=(
        "Regime-confirmed touch-wall defense: z_300(iopv_velocity) scaled by "
        "the supporting side's touch-queue z (bid1_qty under a rising "
        "premium, ask1_qty under a falling one) AND |z_300(oir)|, emitted "
        "ONLY when that wall is unusually thick (z >= 1) and the book "
        "regime agrees with the displacement. The single-gate parent "
        "premium_vel_x_touchwall_agree was admitted at +0.1412 but ONLY at "
        "15s (watchlist); adding the slow oir regime leg is the round-9 "
        "recipe for widening a single-horizon entry into multi-horizon "
        "form. A fat committed queue at the executable level AND a quoting "
        "regime leaning with the displacement means AP restorers must chew "
        "through displayed commitment while the whole book opposes them -- "
        "the displacement persists beyond 15s; thin-wall or regime-conflict "
        "rows are exactly zero. The value carries the displacement sign; "
        "predicted positive RankIC at 15-300s."
    ),
    info_set="iopv_velocity, bid1_qty, ask1_qty, oir",
    inspiration=(
        "iter-003 R10A family brief direction 14: develop the single-"
        "horizon watchlist touchwall factor (+0.1412 at 15s only) into "
        "multi-horizon form by adding the oir regime leg."
    ),
    compute=compute,
)
