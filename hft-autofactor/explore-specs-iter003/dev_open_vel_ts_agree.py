"""Explore-lane prototype spec (iter-003 R8, family R8C).

dev_open_vel_ts_agree: timescale-confirmation gate on the SPEED of the
stretch away from the opening anchor: 15s velocity of the open-deviation
(bps) emitted only when the 60s velocity shares its sign, amplified by the
60s magnitude. Multi-horizon consensus drift away from / back to the open.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5   # 5 x 3s rows = 15s velocity
LAG60 = 20  # 20 x 3s rows = 60s velocity


def compute(part: pl.DataFrame) -> pl.Series:
    """v15 * |v60| when sign(v15)==sign(v60), else 0; first rows null."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v15 = dev.diff(LAG15)
    v60 = dev.diff(LAG60)
    agree = (v15.sign() == v60.sign()).cast(pl.Float64)
    return part.select((v15 * v60.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_ts_agree",
    mechanism=(
        "Consensus speed of open-anchor stretch. dev_from_open_bps was the "
        "round-2 all-horizon star (the open is the day's first high-"
        "participation consensus and the reference for execution "
        "benchmarks and ETF creation/redemption quoting), and its LEVEL is "
        "a library factor; the velocity derivative with a timescale gate "
        "is the open question. A 15s widening of the stretch corroborated "
        "by the 60s widening means BOTH scalpers and slower allocators "
        "are actively repricing away from the opening consensus -- fresh "
        "information or sustained one-sided flow overcoming the anchor "
        "pull. A 15s move without 60s sign agreement is a single-scale "
        "wobble around the anchor (reversion-prone) and is zeroed. "
        "Negative-consensus rows = coordinated return toward the open: "
        "the documented reversion pressure materializing with multi-"
        "horizon commitment. Because the deviation is normalized by the "
        "open price, velocities are bps-scale and comparable across "
        "sessions; the product form decorrelates from linear momentum "
        "columns, and the anchor normalization separates this from raw "
        "returns (the same 15s return scores differently mid-session vs "
        "near the open depending on accumulated stretch direction)."
    ),
    info_set="mid_px, open_px",
    inspiration=(
        "iter-003 R8C family brief direction 3 (open-deviation dynamics); "
        "round-2 admitted dev_from_open_bps (all five horizons); round-3 "
        "deaths of open_dev_z_accel and open_dev_z products steered toward "
        "the round-6/7 ts_agree consensus structure on the RAW velocity."
    ),
    compute=compute,
)
