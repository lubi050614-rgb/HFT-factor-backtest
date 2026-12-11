"""Explore-lane prototype spec (iter-003 R13, family R13D).

range_pos_vel_x_agree_dur_x_oir_abs_15s: triple with a duration leg --
the 15s range-position velocity weighted by |z_300(oir)| AND by the
sustained three-layer alignment duration, emitted only when the travel,
the regime, the flow and the executable display all share one sign.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND alignment share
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
    """v15 * |z_oir| * alignment dur share, gated on 4-way sign coherence."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG15)
    align3 = ((vc.sign() == zo.sign()) & (zo.sign() == zf.sign())).cast(pl.Float64)
    share3 = align3.rolling_mean(window_size=W, min_samples=W)
    gate = (
        (v15.sign() == zo.sign())
        & (zo.sign() == zf.sign())
        & (zf.sign() == vc.sign())
    ).cast(pl.Float64)
    return part.select((v15 * zo.abs() * share3 * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_x_agree_dur_x_oir_abs_15s",
    mechanism=(
        "Duration-legged continuation triple: the 15s range-position "
        "velocity weighted by |z_300(oir)| and by the sustained "
        "three-layer alignment duration (trailing share of rows with "
        "touch zvel / oir / ofi z-signs all aligned), emitted only when "
        "the travel itself, the resting regime, the live flow and the "
        "executable display all share one sign right now; conflicted "
        "rows are exactly zero. The admitted "
        "range_pos_vel_x_oir_x_touchzvel_triple_15s (retention 1.25) "
        "showed triple structures with a fast kinematic leg survive at "
        "15s; this swaps its instantaneous touch-velocity magnitude leg "
        "for a SLOW structural leg -- minutes of alignment behind the "
        "travel. Envelope travel happening inside an already-sustained "
        "alignment regime is the next step of an established trend, not "
        "a first impulse. Predicted positive RankIC at 15-300s; warm-up "
        "null."
    ),
    info_set="mid_px, oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13D brief direction (c): conviction-weighted duration "
        "x short-horizon kinematics -- a triple structure with a "
        "duration leg on the range anchor."
    ),
    compute=compute,
)
