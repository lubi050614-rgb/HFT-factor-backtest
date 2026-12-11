"""Explore-lane prototype spec (iter-003 R13, family R13D).

dev_open_vel_x_zext_dur_x_wdi_abs_15s: triple with a duration leg -- the
30s deviation-from-open velocity weighted by |z_300(wdi)| AND by the
sustained touch-conc extremity-persistence duration, emitted only when
the stretch, the executable display and the whole-book regime all share
one sign. Premium-free.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND persist share
LAG30 = 10   # 10 x 3s rows = 30s velocity
GATE = 1.5   # |z_300(touch-conc asymmetry)| extremity threshold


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
    """v30 * |z_wdi| * zext-persist share, gated on 3-way sign coherence."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v30 = dev.diff(LAG30)
    zc = _z(_touch_conc_asym(), W)
    zw = _z(pl.col("wdi"), W)
    ext = (zc.abs() >= GATE).cast(pl.Float64)
    share_ext = ext.rolling_mean(window_size=W, min_samples=W)
    gate = ((v30.sign() == zc.sign()) & (zc.sign() == zw.sign())).cast(pl.Float64)
    return part.select((v30 * zw.abs() * share_ext * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_x_zext_dur_x_wdi_abs_15s",
    mechanism=(
        "Extremity-duration-legged anchor triple: the 30s "
        "deviation-from-open velocity weighted by |z_300(wdi)| and by "
        "the sustained extremity-persistence duration (trailing share "
        "of rows with |z_300(touch-conc)| >= 1.5), emitted only when "
        "the stretch velocity, the executable display z-sign and the "
        "whole-book wdi z-sign all agree right now; conflicted rows are "
        "exactly zero. The admitted dev_open_vel_x_wdiz_agree_15s "
        "(retention 1.38) confirmed the open-anchor stretch under the "
        "whole-book lens as a pulse gate; this adds the slow leg -- a "
        "stretch still widening while the executable touch has been "
        "parked in structural extremity for minutes and the full book "
        "stretches with it. Fast kinematics on top of a durable "
        "extremity regime is committed continuation, premium-free. "
        "Predicted positive RankIC at 15-300s; warm-up null."
    ),
    info_set="mid_px, open_px, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13D brief direction (c): conviction-weighted duration "
        "x short-horizon kinematics -- a triple structure with an "
        "extremity-persistence duration leg on the open anchor."
    ),
    compute=compute,
)
