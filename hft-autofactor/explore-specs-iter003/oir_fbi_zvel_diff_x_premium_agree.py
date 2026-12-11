"""Explore-lane prototype spec (iter-003 R10, family R10A).

oir_fbi_zvel_diff_x_premium_agree: premium-backed cross-level divergence --
the contemporaneous gap between the 15s z-velocity of the touch imbalance
and that of the full-book imbalance, weighted by |z_300(iopv_velocity)|,
emitted only when the premium velocity shares the gap sign.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid - total_ask)/(total_bid + total_ask); null on empty book."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """gap * |z_premium_vel| gated on premium-velocity sign agree; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    gap = (zo - zo.shift(LAG)) - (zf - zf.shift(LAG))
    zvp = _z(pl.col("iopv_velocity"), W)
    agree = (gap.sign() == zvp.sign()).cast(pl.Float64)
    return part.select((gap * zvp.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_diff_x_premium_agree",
    mechanism=(
        "Premium-backed cross-level divergence: the contemporaneous gap "
        "between the 15s z-velocity of the touch imbalance (oir) and the "
        "15s z-velocity of the full-book imbalance, weighted by "
        "|z_300(iopv_velocity)| and emitted ONLY when the premium velocity "
        "shares the gap sign. Round 8 admitted the ungated parent "
        "oir_fbi_zvel_diff_15s at all five horizons (+0.0967 at 15s); the "
        "premium regime is a genuinely independent leg -- nav-anchor flow, "
        "not book flow -- so this asks whether the cross-layer gap is "
        "nav-driven. When the executable tip rebuilds bid-heavy FASTER than "
        "the deep book while the premium velocity ALSO runs upward, the "
        "urgency is creation/redemption pressure with direction -- AP "
        "restoration must trade against a gap that is still widening -- so "
        "the move continues at 15-900s; rows whose premium velocity opposes "
        "the gap are exactly zero. The value carries the gap sign; "
        "predicted positive RankIC."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_velocity",
    inspiration=(
        "iter-003 R10A family brief direction 10: premium-velocity gate on "
        "the admitted oir_fbi_zvel_diff_15s; nav-flow regime as the "
        "independent confirmation leg for a pure book-layer signal."
    ),
    compute=compute,
)
