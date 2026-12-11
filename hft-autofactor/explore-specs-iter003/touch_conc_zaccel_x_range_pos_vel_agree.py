"""Explore-lane prototype spec (iter-003 R15, family R15D).

touch_conc_zaccel_x_range_pos_vel_agree: VELOCITY upgrade of the admitted
range-position LEVEL lens on the touch-concentration z-acceleration axis --
the second difference of the touch-conc z-score weighted by the z-scored
15s envelope-travel velocity and emitted only when the travel shares the
acceleration's sign.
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
    """zaccel * |z_300(range-pos velocity)| gated on shared sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    za = zc - 2.0 * zc.shift(VEL) + zc.shift(2 * VEL)
    zrv = _z(_range_pos().diff(VEL), W)
    agree = (za.sign() == zrv.sign()).cast(pl.Float64)
    return part.select((za * zrv.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zaccel_x_range_pos_vel_agree",
    mechanism=(
        "Accelerating piling travelling WITH the print: the second "
        "difference of the touch-concentration asymmetry z-score over "
        "successive 15s steps, weighted by |z_300 of the 15s "
        "day-range-position velocity| and emitted ONLY when the "
        "envelope-travel velocity shares the acceleration's sign; "
        "conflict rows are exactly zero. The admitted parent "
        "(touch_conc_zaccel_x_range_pos_agree, R13 t 11.3 ret 1.13) "
        "conditions the acceleration axis on the range-position LEVEL "
        "(a slow, state-like residency dimension); this cell swaps the "
        "lens to its first derivative, the TRAVEL dimension. Level and "
        "velocity of the same anchor are different information (R14A "
        "admitted both as separate quad legs): bid piling that is still "
        "steepening WHILE the print is actively traversing the envelope "
        "in the same direction is commitment being executed right now, "
        "not merely residency near a boundary -- motion confirms the "
        "compounding pulse. The value carries the acceleration "
        "direction; predicted positive RankIC at 15-300s; warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, mid_px",
    inspiration=(
        "iter-003 R15D brief direction (b): rangeposvel as lens -- the "
        "velocity upgrade of the admitted range-position level lens on "
        "the touchconc zaccel agree form."
    ),
    compute=compute,
)
