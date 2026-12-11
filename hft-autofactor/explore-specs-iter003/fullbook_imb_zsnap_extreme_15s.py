"""Explore-lane prototype spec (iter-003 R7C, family R7C).

fullbook_imb_zsnap_extreme_15s: SNAP-extremity product on the full-book
imbalance. The 4th difference of z (15s snap) weighted by |z|. Tests the
derivative ladder on the widest book imbalance base.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity, acceleration, jerk, snap


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid_vol - total_ask_vol) / (sum); null if no book volume."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """d4z * |z| where d4z = 15s snap of z (diff of the jerk).

    Warm-up rows null (z warm-up propagates through four shifts).
    """
    z = _z(_fullbook_imb(), W)
    dz = z - z.shift(LAG)        # 15s velocity of z
    d2z = dz - dz.shift(LAG)     # 15s acceleration of z
    d3z = d2z - d2z.shift(LAG)   # 15s jerk of z (3rd derivative)
    d4z = d3z - d3z.shift(LAG)   # 15s snap of z (4th derivative)
    return part.select((d4z * z.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fullbook_imb_zsnap_extreme_15s",
    mechanism=(
        "Snap-weighted full-book stretch: the 15s snap of "
        "z_300(fullbook_imb) -- the 4th difference -- weighted by |z|. "
        "The snap (d4z) fires only when the jerk itself changes -- a "
        "discontinuity in the curvature-break pattern of the full-book "
        "imbalance regime. The full-book imbalance is the widest book "
        "imbalance (total bid vs ask volume across the entire visible "
        "depth); its snap isolates the rarest meta-regime breaks in "
        "aggregate passive liquidity positioning: moments where the "
        "pattern of acceleration breaks itself broke. Against a stretched "
        "full-book regime (high |z|), this marks a quantized transition "
        "in the broadest quoting-program behavior. Economically distinct "
        "from the oir snap variant: full-book meta-breaks reflect "
        "deeper-liquidity repositioning that the touch alone cannot see. "
        "Sparser and more selective than jerk; tests whether the "
        "derivative ladder extends productively on a broad base."
    ),
    info_set="total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R7C family brief: the 4th derivative (snap) applied to "
        "fullbook_imb, testing whether high-order discontinuities in the "
        "widest book imbalance carry incremental signal."
    ),
    compute=compute,
)
