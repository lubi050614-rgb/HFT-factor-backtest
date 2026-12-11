"""Explore-lane prototype spec (iter-003 R8, family R8D).

touch_conc_asym_vel_z_120s: regime-normalized 60s momentum of the
touch-concentration asymmetry -- unusually FAST head-piling or
head-retreat, bid vs ask, on a trailing-120s clock.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

D = 20  # 20 x 3s rows = 60s momentum step
W = 40  # 40 x 3s rows = 120s trailing z window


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
    """z(diff_60s of touch-concentration asymmetry, 120s); warm-up null."""
    vel = _touch_conc_asym().diff(D)
    return part.select(_z(vel, W).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_asym_vel_z_120s",
    mechanism=(
        "Placement-strategy migration speed, regime-normalized: the 60s "
        "change of the touch-concentration asymmetry (share of each "
        "side's top-5 depth parked at the touch, bid minus ask), "
        "z-scored against its own trailing-120s distribution. Raw "
        "deltas of shape quantities died in early rounds because the "
        "raw scale mixes baseline noise with genuine regime moves; "
        "the z-of-delta form keeps only unusually FAST migrations "
        "relative to recent dynamics. An unusually fast bid-side "
        "head-piling over the minute means market makers are moving "
        "executable size to the tradeable level on BOTH sides of the "
        "touch faster than usual -- a coordinated repositioning that "
        "precedes the consumption/impact it positions for; the mirror "
        "(fast retreat from the touch into deeper levels) flags "
        "liquidity being pulled ahead of expected aggression. The "
        "60s clock complements the 15s event detector sibling: it "
        "measures sustained migration programs rather than single "
        "queue-jump pulses, targeting 30-60s resolution."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R8-D family brief direction 1 (touch concentration "
        "dynamics); round-2 lesson that regime-normalized fast dynamics "
        "survive where raw deltas die (slope_vel_z_120s precedent on a "
        "different boundary)."
    ),
    compute=compute,
)
