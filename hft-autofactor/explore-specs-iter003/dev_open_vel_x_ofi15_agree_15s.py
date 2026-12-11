"""Explore-lane prototype spec (iter-003 R9, family R9D).

dev_open_vel_x_ofi15_agree_15s: twin anchor, flow conditioner: the 30s
velocity of deviation-from-open (bps) emitted only when the 15s order-flow
imbalance points the same way, amplified by |ofi_15s|. Velocity-form
counterpart of the admitted dev_open_z_ofi_agree_15s level-z gate, on a 30s
window to clear the anchor-twin dedup lesson.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG30 = 10  # 10 x 3s rows = 30s velocity


def compute(part: pl.DataFrame) -> pl.Series:
    """v30(dev) * |ofi_15s| when signs agree, else 0; warm-up rows null."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v30 = dev.diff(LAG30)
    flow = pl.col("ofi_15s")
    agree = (v30.sign() == flow.sign()).cast(pl.Float64)
    return part.select((v30 * flow.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_x_ofi15_agree_15s",
    mechanism=(
        "Flow-confirmed open-anchor stretch velocity: the 30s velocity of "
        "the deviation from the opening consensus (bps), gated by sign "
        "agreement with the 15s order-flow imbalance and weighted by "
        "|ofi_15s|. Round 8 admitted the LEVEL-z version of this gate "
        "(dev_open_z_ofi_agree_15s, weakly) and showed the agree-gated "
        "VELOCITY shape is the stronger form on the twin range-position "
        "anchor; this is the velocity upgrade of the admitted weak cell. "
        "Because the two anchors are near-twins (round 8 deduped "
        "dev_open_vel_ts_agree vs range_pos_vel_ts_agree at rho 0.92), "
        "the velocity window is 30s rather than the champion's 15s -- the "
        "brief's differentiation rule: distinct window or weighting, not "
        "base alone. A stretch from the open still widening over a "
        "half-minute while book-delta flow pours in the same direction is "
        "an anchored trend being actively supplied (continuation "
        "candidate); stretch rows where flow rebuilds against them are "
        "exactly zero (the absorption/fade rows, the divergence cell's "
        "territory)."
    ),
    info_set="mid_px, open_px, ofi_15s",
    inspiration=(
        "iter-003 R9D family brief direction 3: twin anchor with the flow "
        "conditioner; round-8 admission of dev_open_z_ofi_agree_15s and of "
        "the velocity agree-gate on the twin anchor; round-8 anchor-twin "
        "dedup lesson steered to a 30s velocity window."
    ),
    compute=compute,
)
