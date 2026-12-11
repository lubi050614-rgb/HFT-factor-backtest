"""Explore-lane prototype spec (iter-003 R9, family R9C).

touch_deep_veldiff_change_15s: the 15s CHANGE of the touch-vs-deep
z-velocity difference (oir minus full-book) -- propagation ACCELERATION
between the executable layer and the reserves.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback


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
    """z_300( d/dt[ zvel15(oir) - zvel15(fbi) ] ); warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vd = (zo - zo.shift(VEL)) - (zf - zf.shift(VEL))  # layer velocity gap
    change = vd - vd.shift(VEL)                       # 15s change of the gap
    return part.select(_z(change, W).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_deep_veldiff_change_15s",
    mechanism=(
        "Propagation acceleration between layers: the 15s change of the "
        "touch-minus-deep z-velocity difference (oir velocity minus "
        "full-book velocity), regime-normalized. The level of that "
        "difference says which layer is currently faster; its CHANGE "
        "says whether the cross-layer gap is WIDENING or CLOSING -- the "
        "second derivative of liquidity migration. A gap widening in "
        "favor of the touch (positive change) marks the executable "
        "level racing ahead of the reserves at an increasing rate, "
        "urgency concentrating right where it trades; a gap closing "
        "(negative change) marks the reserves catching up to a head "
        "that ran ahead, i.e. the backing arriving. Because it is the "
        "acceleration of an already-relative quantity, it reacts faster "
        "than either the divergence level or the lead factor, suiting "
        "the shortest horizons. Strictly trailing windows."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9-C family brief direction 12 (change of the touch-"
        "vs-deep velocity difference -- propagation acceleration "
        "between layers)."
    ),
    compute=compute,
)
