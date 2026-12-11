"""Explore-lane prototype spec (iter-003 R8, family R8C).

gap_prog_vel_oir_agree_15s: VELOCITY of overnight-gap progress confirmed
by touch flow in the gap direction: the 15s change of
r = (mid - pre_close)/(open - pre_close) emitted only when oir pushes the
same way as the progress move (extension vs fill), amplified by |oir|.
Days without a real overnight gap (< 1 tick) are null.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5       # 5 x 3s rows = 15s velocity
EPS_GAP = 1e-3  # below ~1 tick of overnight gap the regime is undefined


def compute(part: pl.DataFrame) -> pl.Series:
    """v * |oir| when sign(v)==sign(oir*sign(gap)), else 0; warm-up and
    gapless-day rows null.

    r = 1 means the opening gap intact, 0 exactly filled, >1 extended,
    <0 overfilled; v = 15s change of r (positive = gap EXTENDING on both
    gap-up and gap-down days). oir*sign(gap) is the touch pressure in
    the gap-extension direction.
    """
    gap = pl.col("open_px") - pl.col("pre_close_px")
    valid = gap.abs() >= EPS_GAP
    r = (
        pl.when(valid)
        .then((pl.col("mid_px") - pl.col("pre_close_px")) / gap)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    v = r.diff(LAG15)
    flow_dir = pl.col("oir") * gap.sign()
    agree = (v.sign() == flow_dir.sign()).cast(pl.Float64)
    raw = v * flow_dir.abs() * agree
    out = (
        pl.when(valid)
        .then(raw)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return part.select(out.alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="gap_prog_vel_oir_agree_15s",
    mechanism=(
        "Flow-confirmed gap-regime velocity. The pre-close is the anchor "
        "for overnight positions and ETF creation/redemption accounting; "
        "r = (mid - pre_close)/(open - pre_close) measures how much of "
        "the overnight repricing survives. Gap dynamics come in two "
        "regimes with opposite microstructure: gap-FILL attracts counter-"
        "trend arbitrage (the opening repricing being given back, Lou-"
        "Polk-Skouras-style overnight/intraday interplay) while gap-"
        "EXTENSION marks the overnight move being ratified intraday. The "
        "VELOCITY of r alone cannot tell a confident fill from drift, so "
        "the gate requires the touch imbalance to push the SAME way: "
        "r falling (filling) while the touch leans against the gap is "
        "quote-supported fill pressure; r rising (extending) with the "
        "touch behind the gap is ratification with quoting commitment. "
        "Conflict rows (fill happening against the touch, or extension "
        "the quotes do not support) are exactly zero. Days without a "
        "meaningful overnight gap (< 1 tick) have no regime and are "
        "null. This is the dynamics the round-3 gap_fill_ratio LEVEL "
        "(IS-dead) never conditioned on, with the agreement gate the "
        "round-5 interaction lessons require."
    ),
    info_set="mid_px, open_px, pre_close_px, oir",
    inspiration=(
        "iter-003 R8C family brief direction 5 (gap-from-pre_close "
        "dynamics conditioned on intraday flow: gap-fill vs gap-extend "
        "regimes); round-3 deaths of gap_fill_ratio and "
        "ofi_z_x_gap_fill_dir steered toward a gated VELOCITY of gap "
        "progress; overnight/intraday return interplay (Lou, Polk & "
        "Skouras 2019)."
    ),
    compute=compute,
)
