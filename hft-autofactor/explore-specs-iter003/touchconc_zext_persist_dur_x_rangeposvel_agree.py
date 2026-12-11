"""Explore-lane prototype spec (iter-003 R15, family R15D).

touchconc_zext_persist_dur_x_rangeposvel_agree: the touch-concentration
z-extremity persistence regime gated on the current envelope-travel velocity
-- the trailing share of extreme-and-travel-confirmed rows, emitted only
while the 15s range-position velocity keeps pointing with the stretched
touch side.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND persistence share
VEL = 5      # 5 x 3s rows = 15s range-pos diff
GATE = 1.5   # |z_300(touch-conc asymmetry)| extremity threshold
EPS = 1e-12  # flat-day guard for the range position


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
    """share(extreme & travel-confirmed) x sign(zc), gated on current travel."""
    zc = _z(_touch_conc_asym(), W)
    zrv = _z(_range_pos().diff(VEL), W)
    gate = (zrv.sign() == zc.sign()).cast(pl.Float64)
    conf = (zc.abs() >= GATE).cast(pl.Float64) * gate
    share = conf.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zc.sign() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_persist_dur_x_rangeposvel_agree",
    mechanism=(
        "Sustained one-sidedness actively travelling: the trailing-300s "
        "share of rows where |z_300(touch-concentration asymmetry)| >= "
        "1.5 AND the z-scored 15s day-range-position velocity points the "
        "same way as the stretched touch side, signed by the current "
        "z-direction, and emitted ONLY while the current travel keeps "
        "confirming; conflict rows exactly zero. The zext-persist "
        "construction (an extreme that survives hundreds of quote "
        "refreshes is re-posted real interest, a positioning regime that "
        "continues rather than reverts) has been superseded in the "
        "library by fade-lineage replacements; adding the anchor-travel "
        "lens is the dimension-change. A stretched executable queue "
        "whose regime ALSO keeps pushing the print through the anchored "
        "day range is structure doing work -- extremity plus motion -- "
        "while a stretched queue under a counter-travelling print is a "
        "wall about to be tested. Predicted POSITIVE RankIC in the "
        "z-direction at 15-300s; warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, mid_px",
    inspiration=(
        "iter-003 R15D brief direction (b): rangeposvel as gate -- "
        "rangeposvel gating the zext persist form (travel-confirmed "
        "extremity regime)."
    ),
    compute=compute,
)
