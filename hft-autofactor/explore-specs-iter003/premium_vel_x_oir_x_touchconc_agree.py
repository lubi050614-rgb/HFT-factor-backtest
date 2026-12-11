"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_vel_x_oir_x_touchconc_agree: triple gate -- premium velocity, book-state
flow (oir) AND touch-concentration asymmetry all same sign: fully confirmed
premium displacement, weighted by both conviction layers.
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


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """zv * |zo| * |zc| gated on all three sharing sign; warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zo = _z(pl.col("oir"), W)
    zc = _z(_touch_conc_asym(), W)
    agree = ((zv.sign() == zo.sign()) & (zv.sign() == zc.sign())).cast(pl.Float64)
    return part.select((zv * zo.abs() * zc.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_oir_x_touchconc_agree",
    mechanism=(
        "Fully confirmed premium displacement: z_300(iopv_velocity) scaled by "
        "|z_300(oir)| AND |z_300(touch-concentration asymmetry)|, emitted ONLY "
        "when all three share sign. Round 8 admitted the two-factor agree cell "
        "(premium velocity x oir, IC champion) and the touch-concentration "
        "z-velocity as separate sources; this is their joint confirmation cell. "
        "When the premium is expanding, the top-of-book is bid-heavy, AND "
        "queue size is actively piling at the executable bid touch, demand is "
        "stacked on every layer at once -- displayed, concentrated at the "
        "tradeable level, and still moving -- so the AP creation/redemption "
        "restoration faces the maximum opposing interest and the displacement "
        "CONTINUES at 15-300s. The triple gate isolates the highest-conviction "
        "subset of the champion's row set; rows failing ANY gate (including "
        "the oir-agree-but-touch-neutral middle) are exactly zero, so the "
        "factor cannot leak the unbacked or partially-backed episodes that "
        "the divergence/fade specs own."
    ),
    info_set="iopv_velocity, oir, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R9B direction 1: combining round 8's premium-flow agree "
        "champion with the touch-concentration layer (queue-position signaling "
        "at the executable price) as a third confirmation gate."
    ),
    compute=compute,
)
