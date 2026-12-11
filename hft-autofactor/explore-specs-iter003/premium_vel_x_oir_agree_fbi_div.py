"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_vel_x_oir_agree_fbi_div: CONTRARIAN cell -- premium velocity agrees with
oir (surface confirmation) but the full book lags the touch: demand displayed
without deep reserves, a fade candidate.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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


def compute(part: pl.DataFrame) -> pl.Series:
    """zv * |zo| gated on oir-agree AND touch-leading-deep; warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    gap = (zo - zo.shift(LAG)) - (zf - zf.shift(LAG))
    gate = ((zv.sign() == zo.sign()) & (zv.sign() == gap.sign())).cast(pl.Float64)
    return part.select((zv * zo.abs() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_oir_agree_fbi_div",
    mechanism=(
        "Surface confirmation without deep support -- a fade candidate: "
        "z_300(iopv_velocity) scaled by |z_300(oir)|, emitted ONLY when the "
        "premium velocity agrees with the top-of-book BUT the touch is "
        "outrunning the full book in the same direction (touch z-velocity "
        "above full-book z-velocity). This is the subset of the round-8 "
        "agree champion where the visible confirmation is SKIN-DEEP: the "
        "executable tip is racing ahead while the deep queue stays quiet, "
        "so the bid/ask support behind the displacement is display, not "
        "reserves. Front-loaded urgency without queued backing either "
        "consumes what little depth exists and exhausts, or the posted tip "
        "size is pulled; in both cases the AP restoration trade meets no "
        "sustained opposition and the displacement snaps back. Value "
        "carries the velocity sign, hence the prediction is NEGATIVE RankIC "
        "-- the contrarian companion to the deep-lead agree spec, which "
        "owns the reserve-backed complement. Rows failing either gate are "
        "exactly zero."
    ),
    info_set="iopv_velocity, oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9B direction 6: splitting the premium x oir agree cell "
        "by cross-level velocity structure -- agree-with-oir but "
        "full-book-lags-touch as the unbacked-surface fade cell."
    ),
    compute=compute,
)
