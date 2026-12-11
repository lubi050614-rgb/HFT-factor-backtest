"""Explore-lane prototype spec (iter-003 R13, family R13D).

range_pos_vel_triple_agree_dur_w_vel_abs: duration analog of the admitted
double-confirmed envelope-travel triple -- trailing share of rows where the
15s range-position velocity sign agrees with BOTH z_300(oir) and the
touch-conc z-velocity, weighted by the velocity extremity. Premium-free.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND agreement share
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
    """sign(v15) x |z_300(v15)| x trailing triple-agreement share."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    zo = _z(pl.col("oir"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG15)
    zv = _z(v15, W)
    agree = ((v15.sign() == zo.sign()) & (v15.sign() == vc.sign())).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * v15.sign() * zv.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_triple_agree_dur_w_vel_abs",
    mechanism=(
        "Conviction-scaled sustained double-confirmed envelope travel: "
        "the duration analog of the admitted "
        "range_pos_vel_x_oir_x_touchzvel_triple_15s (retention 1.25) -- "
        "trailing-300s SHARE of rows where the 15s range-position "
        "velocity sign agrees with BOTH z_300(oir) and the "
        "touch-concentration z-velocity, signed by the travel and "
        "weighted by |z_300(v15)|. The parent gates single travel "
        "pulses on both confirming legs; the duration form measures "
        "whether the envelope keeps travelling under simultaneous "
        "resting-regime and executable-display confirmation for "
        "minutes, and the velocity-extremity weight keeps only travels "
        "still moving hard. Sustained doubly-confirmed travel is "
        "stacked demand, not drift; new anchor-family duration "
        "substrate. Predicted positive RankIC at 15-300s like the "
        "parent; warm-up null, never zero-filled."
    ),
    info_set="mid_px, oir, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13D brief direction (a): dev_open/range_pos family "
        "durations weighted by velocity -- the admitted retention-1.25 "
        "double-confirmed travel triple turned into a "
        "conviction-weighted duration."
    ),
    compute=compute,
)
