"""Explore-lane prototype spec (iter-003 R13, family R13B).

touch_conc_zaccel_x_range_pos_agree: second difference of the
touch-concentration z-score, weighted by |day-range position - 0.5| and
emitted only when the centered range position shares the acceleration's
sign. Boundary-proximity lens on the acceleration axis.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100       # 100 x 3s rows = 300s trailing z window
VEL = 5       # 5 x 3s rows = 15s step; acceleration = two successive 5-row diffs
EPS = 1e-12   # flat-day guard for the range position


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _range_pos_centered() -> pl.Expr:
    """(mid - cum_min)/(cum_max - cum_min) - 0.5; null while range ~ 0."""
    mid = pl.col("mid_px")
    hi = mid.cum_max()
    lo = mid.cum_min()
    rng = hi - lo
    pos = (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return pos - 0.5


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
    """zaccel * |range pos - 0.5| gated on sharing sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    cpos = _range_pos_centered()
    agree = (za.sign() == cpos.sign()).cast(pl.Float64)
    return part.select((za * cpos.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_range_pos_agree",
    mechanism=(
        "Accelerating piling into the day's boundary: the second "
        "difference of the touch-concentration asymmetry z-score over "
        "successive 15s steps, weighted by the distance of the mid from "
        "the middle of the intraday range (|range_pos - 0.5|) and "
        "emitted ONLY when the centered range position shares the "
        "acceleration's sign; mid-range or conflicting rows are exactly "
        "zero. The range-position anchor family is an admitted, "
        "near-orthogonal signal source, and the acceleration axis "
        "confirms with oir/ofi/wdi book lenses, but never with the "
        "price-location state. Bid piling that is STILL steepening "
        "while price presses the day HIGH is executable commitment "
        "loading directly under the stop cluster above: breakout fuel "
        "being stacked where resting orders amplify any break, so the "
        "pulse continues through the boundary in its sign direction "
        "(mirror logic at the day low). Predicted positive RankIC at "
        "15-300s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, mid_px",
    inspiration=(
        "iter-003 R13B direction (a): range_pos states as third lens on "
        "the touch acceleration axis -- the boundary-proximity state "
        "mirroring the admitted wdi-agree construction."
    ),
    compute=compute,
)
