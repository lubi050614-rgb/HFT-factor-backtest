"""Explore-lane prototype spec (iter-003 R11, family R11C).

touch_conc_zaccel_x_oir_x_ofi_triple: second difference of the
touch-concentration z-score (queue-piling pulse that is itself steepening),
weighted by |z_300(oir)| x |z_300(ofi_15s)| and emitted only when BOTH flow
lenses share the acceleration's sign. Acceleration-order upgrade of the
project champion's velocity triple.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
VEL = 5  # 5 x 3s rows = 15s step; acceleration = two successive 5-row diffs


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """zaccel * |z_oir| * |z_ofi15| gated on all three sharing sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = ((za.sign() == zo.sign()) & (za.sign() == zf.sign())).cast(pl.Float64)
    return part.select((za * zo.abs() * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_oir_x_ofi_triple",
    mechanism=(
        "Accelerating queue-piling at the executable price: the second "
        "difference of the touch-concentration asymmetry z-score over "
        "successive 15s steps (the z-velocity that is itself steepening), "
        "weighted by |z_300(oir)| x |z_300(ofi_15s)| and emitted ONLY when "
        "both flow lenses share the acceleration's sign. This is the "
        "acceleration-order upgrade of the project champion "
        "touch_conc_zvel_x_oir_x_ofi_triple (+0.2061 OOS IC at 15s, R10): "
        "same two independent flow confirmations, but the carried pulse is "
        "the second derivative, isolating the subset where executable "
        "commitment is not merely arriving but COMPOUNDING. A bid-side "
        "concentration pulse steepening while the quoting regime and fresh "
        "book-delta flow are both bid-side is urgency building on every "
        "layer, so its impact continues. Gate-failure rows are exactly "
        "zero; the value carries the pulse sign, predicted positive RankIC "
        "at 15-300s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir, ofi_15s",
    inspiration=(
        "iter-003 R11C direction 1: acceleration-order variant of the "
        "round-10 project champion touch_conc_zvel_x_oir_x_ofi_triple -- "
        "does the second difference beat the velocity under the champion's "
        "own double-flow confirmation?"
    ),
    compute=compute,
)
