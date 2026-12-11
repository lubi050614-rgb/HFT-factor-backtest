"""Explore-lane prototype spec (iter-003 R8, family R8C).

range_ext_oir_agree_60s: signed 60s envelope extension (net upside minus
downside migration of the day extremes, bps) confirmed by the touch:
emitted only when the extension sign matches the oir sign, amplified by
|oir|. Confirmed breakouts vs unconfirmed stop-probes.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 20  # 20 x 3s rows = 60s extension window


def compute(part: pl.DataFrame) -> pl.Series:
    """e60 * |oir| when sign(e60)==sign(oir), else 0; first rows null.

    e60 = (diff_20(high_px) + diff_20(low_px)) / mid * 1e4: high diffs
    are >= 0 (running max) and low diffs <= 0 (running min), so the sum
    is the NET upside envelope migration in bps over the last 60s.
    """
    d_up = pl.col("high_px").diff(W)
    d_dn = pl.col("low_px").diff(W)
    e60 = (d_up + d_dn) / pl.col("mid_px") * 1e4
    flow = pl.col("oir")
    agree = (e60.sign() == flow.sign()).cast(pl.Float64)
    return part.select((e60 * flow.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_ext_oir_agree_60s",
    mechanism=(
        "Touch-confirmed boundary migration: the net 60s extension of the "
        "day's envelope (how many bps more the day-high climbed than the "
        "day-low fell) gated on agreement with the top-of-book imbalance. "
        "An upside envelope extension WITH a bid-heavy touch is a "
        "CONFIRMED breakout attempt: displayed quoting commitment stands "
        "behind the trades lifting beyond every earlier price, the pair "
        "that stop-cascade mechanics reward with continuation. An upside "
        "extension against an OFFER-heavy touch is a suspect probe -- "
        "price poking through on thin quotes while the book leans the "
        "other way (stop-hunt candidate) -- and is zeroed, as is the "
        "mirror downside pair. The raw unsigned/unfiltered version of "
        "extreme migration died in round 2 (net_extreme_drift_600s, OOS "
        "collapse): the confirmation gate is the structural fix, keeping "
        "only the coherent pressure cells. Weighting by |oir| scales with "
        "the strength of the quote-side commitment. Distinct from the "
        "sibling range_up_share_300s (occupancy fraction, 300s, no flow "
        "leg): this is the magnitude-and-confirmation cell at the fast "
        "60s clock."
    ),
    info_set="high_px, low_px, mid_px, oir",
    inspiration=(
        "iter-003 R8C family brief direction 4 (range expansion signed by "
        "mid direction, flow-conditioned); round-2 death of unconditioned "
        "extreme drift; agreement gating per the round-5 lesson that "
        "state x flow interactions live only with the right gate "
        "structure; oir as live touch base per round-6."
    ),
    compute=compute,
)
