"""Explore-lane prototype spec (iter-003 R13, family R13B).

touch_conc_zaccel_x_fbi_agree: second difference of the touch-concentration
z-score, weighted by |z_300(full-book imbalance)| and emitted only when the
whole-book imbalance shares the acceleration's sign. Deep-mass lens on the
acceleration axis (level state, not the lead gap or velocity difference).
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
    """zaccel * |z_fbi| gated on fbi sharing accel sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zf = _z(_fullbook_imb(), W)
    agree = (za.sign() == zf.sign()).cast(pl.Float64)
    return part.select((za * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_fbi_agree",
    mechanism=(
        "Deep-mass-confirmed accelerating queue-piling: the second "
        "difference of the touch-concentration asymmetry z-score over "
        "successive 15s steps, weighted by |z_300(full-book imbalance)| "
        "and emitted ONLY when the total bid-vs-ask reserve imbalance "
        "shares the acceleration's sign; gate-failure rows are exactly "
        "zero. The acceleration axis already confirms with oir/ofi/wdi "
        "and with the full book's LEAD and relative VELOCITY, but never "
        "with the full book's LEVEL state itself: this asks whether the "
        "entire visible reserve stack is presently leaning the same way "
        "the executable curvature is compounding. Steepening one-sided "
        "piling at the touch while the whole book's mass leans with it "
        "is every layer of displayed interest aligned behind the pulse, "
        "so its impact continues in the value's sign direction. "
        "Predicted positive RankIC at 15-300s."
    ),
    info_set=(
        "total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R13B direction (a): fbi agree states as third lens on "
        "the touch acceleration axis -- the full-book LEVEL state "
        "mirroring the admitted wdi-agree construction."
    ),
    compute=compute,
)
