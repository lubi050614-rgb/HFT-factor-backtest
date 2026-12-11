"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_vel_x_fbi_zvel_diff_agree: premium velocity backed by touch-leading-deep
divergence -- urgency at the executable tip outpacing the full book supports
the displacement.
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
    """zv * |z(touch-vs-deep zvel gap)| gated on shared sign; warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    gap = (zo - zo.shift(LAG)) - (zf - zf.shift(LAG))
    dg = _z(gap, W)
    agree = (zv.sign() == dg.sign()).cast(pl.Float64)
    return part.select((zv * dg.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_fbi_zvel_diff_agree",
    mechanism=(
        "Premium displacement with executable-tip urgency: z_300(iopv_velocity) "
        "scaled by the magnitude of the regime-normalized touch-vs-full-book "
        "z-velocity gap (oir improving faster than the whole visible book), "
        "emitted ONLY when the gap points the same way as the premium "
        "velocity. Round 8 admitted the raw divergence as a standalone factor "
        "(touch racing ahead of the queue precedes consumption of the ask "
        "stack); here it conditions the premium flow. A premium expanding "
        "while the executable layer accelerates bid-heavy FASTER than the "
        "deep book is being driven by traders willing to pay up at the "
        "tradeable levels -- front-loaded demand that has not yet surfaced "
        "as deep-book commitment, i.e. the most time-critical leg of the "
        "displacement -- so the ETF move continues at 15-60s before the "
        "deep queue catches up or the AP arb arrives. Rows where the gap is "
        "zero, neutral, or opposite are exactly zero (deep-led episodes "
        "belong to the companion lead-agree spec)."
    ),
    info_set="iopv_velocity, oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9B direction 3: using the admitted oir_fbi_zvel_diff_15s "
        "cross-level divergence as a directional gate on round 8's premium "
        "velocity flow."
    ),
    compute=compute,
)
