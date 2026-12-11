"""Explore-lane prototype spec (iter-003 R10, family R10A).

premium_momentum_x_oir_x_touchconc_triple: triple-confirmed premium momentum
-- the 60s sign-persistence momentum of z_300(iopv_velocity) gated by
z_300(oir) AND z_300(touch-concentration asymmetry) both agreeing. Champion
recipe applied to the admitted momentum parent.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
M = 20   # 20 x 3s rows = 60s momentum window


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
    """mom * |z_oir| * |z_touchconc| gated on all three sharing sign; warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    mom = (zv * zv.abs()).rolling_mean(window_size=M, min_samples=M)
    zo = _z(pl.col("oir"), W)
    zc = _z(_touch_conc_asym(), W)
    agree = ((mom.sign() == zo.sign()) & (mom.sign() == zc.sign())).cast(pl.Float64)
    return part.select((mom * zo.abs() * zc.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_momentum_x_oir_x_touchconc_triple",
    mechanism=(
        "Touch-confirmed premium momentum: the 60s sign-persistence momentum "
        "of z_300(iopv_velocity) (mean of signed |z|-weighted velocity), "
        "emitted ONLY when z_300(oir) AND z_300(touch-concentration "
        "asymmetry) both agree with the momentum sign, weighted by both "
        "conviction layers. Round 9 admitted the parent "
        "premium_momentum_x_oir_agree (+0.1630 at 15s), and the round-9 "
        "CHAMPION was built by adding exactly this touch-concentration leg "
        "to the premium-velocity agree cell (+0.1890, replacing the R8 "
        "champion at rho 0.974) -- this applies the champion recipe to the "
        "momentum base. A premium drifting one way for a full minute has a "
        "program behind it; when the book regime AND the executable queue "
        "pile concur, demand is stacked on every layer and the drift "
        "CONTINUES rather than being absorbed by AP closure. Conflict rows "
        "are exactly zero; the value carries the momentum sign, predicted "
        "positive RankIC at 15-300s."
    ),
    info_set="iopv_velocity, oir, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R10A family brief direction 5: champion recipe (premium "
        "base x oir agree x touch-conc agree) applied to the admitted "
        "premium_momentum_x_oir_agree parent."
    ),
    compute=compute,
)
