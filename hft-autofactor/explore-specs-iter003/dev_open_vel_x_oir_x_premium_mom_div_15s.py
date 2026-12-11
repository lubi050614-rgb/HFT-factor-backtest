"""Explore-lane prototype spec (iter-003 R11, family R11D).

dev_open_vel_x_oir_x_premium_mom_div_15s: book-supported open-anchor stretch
velocity AGAINST the 60s premium momentum program -- a full-minute premium
drift running the other way; weighted by |z_300(oir)| x |mom|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
LAG30 = 10  # 10 x 3s rows = 30s velocity lookback
M = 20      # 20 x 3s rows = 60s momentum window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """v30 * |zo| * |mom| * 1[oir agrees] * 1[mom opposes]; null warm-up."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v30 = dev.diff(LAG30)
    zo = _z(pl.col("oir"), W)
    zv = _z(pl.col("iopv_velocity"), W)
    mom = (zv * zv.abs()).rolling_mean(window_size=M, min_samples=M)
    oir_agree = (v30.sign() == zo.sign()).cast(pl.Float64)
    prem_div = (v30.sign() != mom.sign()).cast(pl.Float64)
    return part.select(
        (v30 * zo.abs() * mom.abs() * oir_agree * prem_div).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_x_oir_x_premium_mom_div_15s",
    mechanism=(
        "Open-anchor stretch against the premium program: the 30s stretch "
        "velocity weighted by |z_300(oir)| x |mom|, where mom is the "
        "admitted 60s sign-persistence momentum of z_300(iopv_velocity) "
        "(the premium_momentum_x_oir_agree base) used as the OPPOSING leg; "
        "emitted only when the slow book regime supports the stretch while "
        "a full minute of premium momentum has persisted in the other "
        "direction. Momentum is the slowest statement of program flow -- a "
        "persistent minute-long premium drift against a book-supported "
        "stretch means AP restoration/creation flow has been assembling "
        "against it on the fundamental channel for some time, so the "
        "stretch fades. Value carries the stretch velocity sign; predicted "
        "NEGATIVE RankIC at 15-300s. Momentum-agreeing rows are exactly "
        "zero."
    ),
    info_set="mid_px, open_px, oir, iopv_velocity",
    inspiration=(
        "iter-003 R11D family brief recipe 4: the admitted premium "
        "momentum persistence base as the opposing leg on the dev-from-open "
        "anchor, porting the round-10 negative premium-interaction recipe."
    ),
    compute=compute,
)
