"""Explore-lane prototype spec (iter-003 R12, family R12B).

touch_conc_zaccel_x_oir_agree: second difference of the touch-concentration
z-score (queue-piling pulse that is itself steepening), weighted by
|z_300(oir)| and emitted only when the resting quoting regime shares the
acceleration's sign. The single oir leg of the admitted triple.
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
    """zaccel * |z_oir| gated on oir sharing the accel sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zo = _z(pl.col("oir"), W)
    agree = (za.sign() == zo.sign()).cast(pl.Float64)
    return part.select((za * zo.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_oir_agree",
    mechanism=(
        "Accelerating queue-piling under resting-regime confirmation: the "
        "second difference of the touch-concentration asymmetry z-score "
        "over successive 15s steps, weighted by |z_300(oir)| and emitted "
        "ONLY when the top-of-book quoting regime shares the "
        "acceleration's sign; gate-failure rows are exactly zero. This is "
        "the single-leg decomposition of the admitted "
        "touch_conc_zaccel_x_oir_x_ofi_triple: it isolates what the "
        "quoting-regime leg alone confirms when executable curvature is "
        "compounding. A bid-side concentration pulse that is steepening "
        "while the resting book leans bid-side is commitment ratified on "
        "the display layer, so its price impact continues rather than "
        "being pulled. Losing the ofi leg it fires on a superset of the "
        "triple's rows -- wider coverage, thinner confirmation. Predicted "
        "positive RankIC at 15-300s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir",
    inspiration=(
        "iter-003 R12B direction 1: the missing single non-premium legs "
        "of the admitted acceleration triple -- here the oir resting-"
        "regime leg alone."
    ),
    compute=compute,
)
