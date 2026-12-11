"""Explore-lane prototype spec (iter-003 R9, family R9D).

dev_open_vel_x_oir_agree_15s: open-anchor stretch VELOCITY under the touch
agreement gate: the 30s velocity of deviation-from-open (bps) emitted only
when the trailing-300s oir regime points the same way, amplified by
|z_300(oir)|. Twin-anchor counterpart of the round-8 champion
range_pos_vel_oir_agree_15s, differentiated by anchor, velocity window (30s
vs 15s) and regime-z weighting (vs raw |oir|).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG30 = 10  # 10 x 3s rows = 30s velocity
W = 100     # 100 x 3s rows = 300s trailing z window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """v30(dev) * |z_oir| when sign(v30)==sign(z_oir), else 0; warm-up null."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v30 = dev.diff(LAG30)
    zg = _z(pl.col("oir"), W)
    agree = (v30.sign() == zg.sign()).cast(pl.Float64)
    return part.select((v30 * zg.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_x_oir_agree_15s",
    mechanism=(
        "Touch-regime-confirmed open-anchor stretch velocity: the 30s "
        "velocity of the deviation from the opening consensus (bps), "
        "emitted only when the trailing-300s touch-imbalance regime "
        "z_300(oir) leans the same way, weighted by the regime extremity. "
        "Round 8 proved the agreement-gated VELOCITY form alive on the "
        "twin range-position anchor (range_pos_vel_oir_agree_15s: 15s OOS "
        "IC +0.1263, max panel corr 0.239) while the round-2 linear "
        "position-x-flow product died IS-dead; this ports the live form to "
        "the open anchor, which round 8 showed is a near-twin BASE "
        "(dev_open_vel_ts_agree deduped vs range_pos_vel_ts_agree at rho "
        "0.92), so the differentiation is carried by the conditioner and "
        "the window: the gate here is the SUSTAINED quoting-regime z (not "
        "the instantaneous oir) and the velocity is 30s (not 15s). A "
        "stretch from the open still widening while the book regime has "
        "been rebuilding the same way is an anchored trend with fresh "
        "quote-side fuel (continuation); a widening against the regime is "
        "zeroed here and scored by the companion divergence spec."
    ),
    info_set="mid_px, open_px, oir",
    inspiration=(
        "iter-003 R9D family brief direction 1: champion form on the twin "
        "anchor; round-8 admission of range_pos_vel_oir_agree_15s and the "
        "dev/range-pos anchor-twin dedup lesson (differentiate via "
        "conditioner/form, not base alone)."
    ),
    compute=compute,
)
