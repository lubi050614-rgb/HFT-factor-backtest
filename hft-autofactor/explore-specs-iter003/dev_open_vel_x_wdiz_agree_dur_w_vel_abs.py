"""Explore-lane prototype spec (iter-003 R13, family R13D).

dev_open_vel_x_wdiz_agree_dur_w_vel_abs: duration analog of the admitted
whole-book-confirmed open-anchor stretch cell -- trailing share of rows
where the 30s deviation-from-open velocity sign agrees with the wdi
regime z-sign, weighted by the velocity extremity. Premium-free.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND agreement share
LAG30 = 10   # 10 x 3s rows = 30s velocity


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(v30) x |z_300(v30)| x trailing wdi-agreement share."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v30 = dev.diff(LAG30)
    zw = _z(pl.col("wdi"), W)
    zv = _z(v30, W)
    agree = (v30.sign() == zw.sign()).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * v30.sign() * zv.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_x_wdiz_agree_dur_w_vel_abs",
    mechanism=(
        "Conviction-scaled sustained whole-book-confirmed stretch: the "
        "duration analog of the admitted dev_open_vel_x_wdiz_agree_15s "
        "(retention 1.38, 4 horizons -- OOS stronger than IS) -- "
        "trailing-300s SHARE of rows where the 30s deviation-from-open "
        "velocity sign agrees with the 5-level depth-imbalance regime "
        "z-sign, signed by the stretch velocity and weighted by "
        "|z_300(v30)|. The parent gates isolated pulses; the duration "
        "form asks whether minutes of unbroken whole-book confirmation "
        "of the stretch -- demand stacked behind the move on every "
        "visible level for most of the last five minutes -- is the "
        "regime worth holding, and the velocity-extremity weight "
        "concentrates it on stretches still racing. New anchor-family "
        "duration substrate (no dev_open dur form exists). Predicted "
        "positive RankIC at 15-300s like the parent; warm-up null, "
        "never zero-filled."
    ),
    info_set="mid_px, open_px, wdi",
    inspiration=(
        "iter-003 R13D brief direction (a): dev_open/range_pos family "
        "durations weighted by velocity -- the admitted retention-1.38 "
        "wdi-confirmed stretch cell turned into a conviction-weighted "
        "duration."
    ),
    compute=compute,
)
