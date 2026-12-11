"""Explore-lane prototype spec (iter-003 R10, family R10A).

premium_zaccel_x_totalvol_imb_agree: premium curvature under the WHOLE-BOOK
reserve lens -- the 15s z-acceleration of z_300(iopv_premium) emitted ONLY
when its sign agrees with the z of the full visible-book imbalance, weighted
by the imbalance extremity. Substitutes R10A slot 8 (the briefed name
collided with the admitted R8 factor premium_zaccel_x_ofi15_agree).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing z window
LAG = 5   # 5 x 3s rows = 15s lookback for velocity and acceleration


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
    """d2z * |z(full-book imb)| gated on shared sign; warm-up null."""
    z = _z(pl.col("iopv_premium"), W)
    dz = z - z.shift(LAG)
    d2z = dz - dz.shift(LAG)
    zg = _z(_fullbook_imb(), W)
    agree = (d2z.sign() == zg.sign()).cast(pl.Float64)
    return part.select((d2z * zg.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_zaccel_x_totalvol_imb_agree",
    mechanism=(
        "Premium curvature backed by the WHOLE visible book: the 15s "
        "z-acceleration of z_300(iopv_premium), weighted by |z_300 of the "
        "full visible-book imbalance (total_bid_vol vs total_ask_vol)| and "
        "emitted ONLY when the curvature sign agrees with the book-wide "
        "reserve skew. The admitted premium-zaccel parents conditioned on "
        "the touch level (ofi_15s, R8 admittee) and on the top-of-book "
        "ratio (oir, +0.1433 in round 9); this ports the agree gate to "
        "the broadest cross-level lens in the panel -- ALL displayed "
        "resting interest, not one price level. Curvature still building "
        "while the market's total resting quantity leans the same way is "
        "demand stacked across the whole quoting surface, and AP "
        "restoration must work against a book-wide gradient, so the "
        "accelerating displacement continues at 15-300s. The full-book "
        "imbalance is slower than oir and decorrelated from the touch-"
        "ratio conditioner, giving the zaccel family a genuinely "
        "independent second leg. Disagreement rows are exactly zero."
    ),
    info_set="iopv_premium, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10A family brief slot 8 (premium zaccel second-leg "
        "variants), substituted to whole-book imbalance after the briefed "
        "ofi15 name collided with the admitted R8 factor; "
        "premium_vel_x_totalvol_imb_agree showed the whole-book lens is "
        "live on premium velocity."
    ),
    compute=compute,
)
