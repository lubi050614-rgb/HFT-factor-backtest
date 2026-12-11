"""Explore-lane prototype spec (iter-003 R8, family R8C).

gap_ext_vel_ts_agree: timescale-confirmation gate on OVERNIGHT-GAP-DIRECTION
price velocity: the deviation from pre_close (bps) re-signed into the gap-
extension direction; 15s velocity emitted only when the 60s velocity agrees
in sign, amplified by the 60s magnitude. Multi-horizon consensus gap
extension vs consensus gap fill.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG15 = 5   # 5 x 3s rows = 15s velocity
LAG60 = 20  # 20 x 3s rows = 60s velocity


def compute(part: pl.DataFrame) -> pl.Series:
    """v15_ext * |v60_ext| when signs agree, else 0; first rows null.

    v_ext = diff(dev_from_preclose_bps) * sign(gap): positive =
    intraday price action EXTENDING the overnight repricing, negative =
    giving it back (filling). Zero-gap days contribute exactly 0.
    """
    gap = pl.col("open_px") - pl.col("pre_close_px")
    sgn = gap.sign()
    dev_pc = (pl.col("mid_px") - pl.col("pre_close_px")) / pl.col(
        "pre_close_px"
    ) * 1e4
    v15 = dev_pc.diff(LAG15) * sgn
    v60 = dev_pc.diff(LAG60) * sgn
    agree = (v15.sign() == v60.sign()).cast(pl.Float64)
    return part.select((v15 * v60.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="gap_ext_vel_ts_agree",
    mechanism=(
        "Consensus resolution of the overnight repricing: the deviation "
        "from the previous close, re-signed so POSITIVE always means the "
        "intraday session is extending the overnight gap and NEGATIVE "
        "always means it is giving the gap back. The 15s extension/"
        "fill velocity corroborated by the 60s velocity (sign agreement, "
        "magnitude amplification) isolates multi-horizon consensus "
        "resolution: both scalpers and slower flows participating in the "
        "same gap decision. Single-scale wobbles are zeroed. Gap-fill "
        "literature (overnight moves partially revert intraday as the "
        "opening auction's thin information gets re-priced with "
        "participation) predicts fills to persist once consensus starts; "
        "consensus EXTENSION instead marks the overnight information "
        "being ratified and built upon. Because the sign is anchored to "
        "the gap direction, the pooled column mixes gap-up and gap-down "
        "days symmetrically -- the statistic measures conviction of the "
        "overnight regime, not raw momentum direction, and decorrelates "
        "from plain momentum columns that flip sign with the day's "
        "direction. Zero-gap days emit zero (no overnight regime to "
        "resolve)."
    ),
    info_set="mid_px, open_px, pre_close_px",
    inspiration=(
        "iter-003 R8C family brief direction 5 (gap dynamics: fill vs "
        "extend regimes); round-6/7 ts_agree consensus template applied "
        "to the gap-re-signed velocity; overnight/intraday return "
        "interplay (Lou, Polk & Skouras 2019). The gap-sign re-signing "
        "avoids the derivative-twin trap with open-deviation velocities "
        "(which are the same series up to a per-day constant)."
    ),
    compute=compute,
)
