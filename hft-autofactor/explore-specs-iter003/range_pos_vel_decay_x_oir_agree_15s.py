"""Explore-lane prototype spec (iter-003 R9, family R9D).

range_pos_vel_decay_x_oir_agree_15s: RECENCY-DECAY-weighted confirmed
envelope velocity: the champion's gated product (15s position velocity x
|oir| x agreement) smoothed by a 20-row linear decay kernel, so recent
confirmed travel dominates while conflict rows contribute exactly zero.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5    # 5 x 3s rows = 15s velocity
DECAY = 20   # 20-row (60s) linear decay kernel
EPS = 1e-12  # below this day-range the position is undefined (flat day)


def _range_pos() -> pl.Expr:
    """Position of mid within the causal intraday high-low range, [0,1]."""
    mid = pl.col("mid_px")
    hi = mid.cum_max()
    lo = mid.cum_min()
    rng = hi - lo
    return (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def _wma(x: pl.Expr, d: int) -> pl.Expr:
    """Causal linearly-weighted moving average (recent-heavy) over d rows.

    weight[k] = (d - k) for shift k = 0..d-1 (current row gets weight d,
    oldest gets 1). Built arithmetically from shifts -- no ewm_mean
    (polars 1.43 ewm_mean NaN-poisons after leading nulls).
    """
    wt = d * (d + 1) // 2
    terms = [(d - k) * x.shift(k) for k in range(d)]
    num = terms[0]
    for t in terms[1:]:
        num = num + t
    return num / wt


def compute(part: pl.DataFrame) -> pl.Series:
    """60s decay-weighted sum of the confirmed velocity product.

    Warm-up rows null (velocity lag + decay kernel).
    """
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    flow = pl.col("oir")
    agree = (v15.sign() == flow.sign()).cast(pl.Float64)
    confirmed = v15 * flow.abs() * agree
    return part.select(_wma(confirmed, DECAY).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_decay_x_oir_agree_15s",
    mechanism=(
        "Decay-weighted confirmed envelope travel: the round-8 champion's "
        "per-row product (15s position velocity x |oir| x agreement gate) "
        "accumulated through a 60s linearly-decayed kernel, so RECENT "
        "confirmed travel dominates the score while conflict rows enter as "
        "exact zeros. The instantaneous champion product is flicker-prone: "
        "a single 3s snapshot of confirmed travel fires and dies. The "
        "decay accumulation turns it into a short-memory STATE: sustained "
        "quote-confirmed envelope migration over the last minute (a "
        "commitment regime) vs sporadic single-snapshot confirmations. "
        "Round 7 established decay-weighting as the variant that survives "
        "dedup against its instantaneous parent (oir_zaccel_ts_agree_decay "
        "admitted beside the parent); applied here to the anchor-velocity "
        "champion. An interval of confirmed travel followed by conflict "
        "scores lower than uninterrupted confirmation, so the factor also "
        "tracks confirmation persistence, not just occurrence."
    ),
    info_set="mid_px, oir",
    inspiration=(
        "iter-003 R9D family brief direction 10: decay-weighted confirmed "
        "velocity; round-7 decay variants of ts_agree survived dedup "
        "beside their instantaneous parents."
    ),
    compute=compute,
)
