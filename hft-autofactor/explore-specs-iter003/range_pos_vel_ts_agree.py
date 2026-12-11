"""Explore-lane prototype spec (iter-003 R8, family R8C).

range_pos_vel_ts_agree: timescale-confirmation gate on the SPEED at which
price travels through the day's high-low range: the 15s range-position
velocity emitted only when the 60s range-position velocity shares its sign,
amplified by the 60s velocity magnitude. Multi-horizon consensus climbs /
descents inside the anchored envelope.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5    # 5 x 3s rows = 15s velocity
LAG60 = 20   # 20 x 3s rows = 60s velocity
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


def compute(part: pl.DataFrame) -> pl.Series:
    """v15 * |v60| when sign(v15)==sign(v60), else 0; warm-up rows null."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    v60 = pos.diff(LAG60)
    agree = (v15.sign() == v60.sign()).cast(pl.Float64)
    return part.select((v15 * v60.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_ts_agree",
    mechanism=(
        "Consensus speed of travel through the anchored intraday envelope. "
        "mid_day_range_pos (round-1, all five horizons, negative IC) proved "
        "that WHERE price sits in the day's high-low range carries "
        "anchoring/stop-zone information, but the LEVEL is a library factor "
        "and its plain 300s delta died IS-dead in round 2. The unexplored "
        "derivative is the VELOCITY with a timescale-confirmation gate "
        "(the round-6/7 winning structure). A 15s position change that the "
        "60s position change corroborates in sign means the market is "
        "traversing the envelope at both scalper and allocator horizons "
        "simultaneously: a fast quote-level push that a slower positioning "
        "layer confirms. Single-scale velocity bursts (15s move without 60s "
        "corroboration) are stop-probes and noise; they are zeroed out. "
        "Because the base is bounded [0,1], the velocity is range-"
        "normalized progress: a small-range day and a large-range day with "
        "equal envelope-progress speed score equally, which separates "
        "anchoring dynamics from raw momentum (and from the panel's linear "
        "momentum/flow columns). The product form is quadratic in the two "
        "velocities, further decorrelating from any single linear column. "
        "Fast consensus climbs into the day-high stop cluster set up the "
        "breakout-vs-rejection resolution that the IC sign resolves "
        "empirically; the round-1 negative-IC prior suggests rejection-"
        "dominance near the anchors."
    ),
    info_set="mid_px",
    inspiration=(
        "iter-003 R8C family brief direction 1 (range-position velocity / "
        "acceleration); round-1 admitted mid_day_range_pos; round-2 death "
        "of range_pos_delta_300s steered away from plain deltas; round-6/7 "
        "ts_agree gate (oir_zaccel_ts_agree all 5 horizons, R7A 14/14 "
        "screen pass) supplies the live multi-scale confirmation structure."
    ),
    compute=compute,
)
