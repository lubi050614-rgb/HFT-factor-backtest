"""Explore-lane prototype spec (iter-003 R12, family R12D).

range_pos_vel_x_ofi15z_agree_15s: envelope-travel velocity confirmed by the
SUSTAINED flow regime: the 15s range-position velocity emitted only when
z_300(ofi_15s) points the same way, weighted by the flow-regime extremity.
Premium-free single-flow leg of the anchor agree-gate family.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
LAG15 = 5    # 5 x 3s rows = 15s velocity
EPS = 1e-12  # below this day-range the position is undefined (flat day)


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _range_pos() -> pl.Expr:
    """Position of mid within the causal intraday high-low range, [0,1]."""
    mid = pl.col("mid_px")
    hi = mid.cum_max()
    lo = mid.cum_min()
    rng = hi - lo
    return (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """v15 * |z_300(ofi_15s)| when signs agree, else 0; warm-up null."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    zf = _z(pl.col("ofi_15s"), W)
    agree = (v15.sign() == zf.sign()).cast(pl.Float64)
    return part.select((v15 * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_x_ofi15z_agree_15s",
    mechanism=(
        "Flow-regime-confirmed envelope travel: the 15s velocity of the "
        "day-range position emitted only when the trailing-300s book-delta "
        "flow regime z_300(ofi_15s) leans the same way, weighted by the "
        "regime extremity. The library holds the oir-gated champion "
        "(range_pos_vel_oir_agree_15s) and the double-confirmed triple; "
        "the single fast-flow leg was tried once on the RAW ofi gate and "
        "died, so the round-12 differentiation is the regime-z component: "
        "the gate and weight use z_300(ofi_15s), matching the live z-gate "
        "idiom of the admitted dev_open_vel_x_oir_agree_15s. Envelope "
        "travel with a sustained aggressor-flow regime leaning the same "
        "way is travel backed by minutes of fresh demand (continuation); "
        "conflict rows are exactly zero. The value carries the travel "
        "direction; predicted positive RankIC at 15-300s."
    ),
    info_set="mid_px, ofi_15s",
    inspiration=(
        "iter-003 R12D brief direction 8: premium-free anchor extension -- "
        "the missing single-flow leg of the range-position velocity "
        "agree-gate family, rebuilt with the regime-z idiom after the "
        "raw-ofi version died."
    ),
    compute=compute,
)
