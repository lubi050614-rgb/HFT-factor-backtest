"""Explore-lane prototype spec (iter-003 R12, family R12A).

triple_odd_oir_dur_w_odd_abs: conviction-scaled odd-oir duration -- the
admitted resting-odd-man dissent share weighted continuously by the ODD
layer's own |z_300|, with no discrete cutoff.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND odd-man share
LAG = 5   # 5 x 3s rows = 15s velocity lookback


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
    """sign(odd oir) x |z_300(oir)| x trailing odd-oir share; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    odd = ((sf == st) & (so != sf)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * so * zo.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_odd_oir_dur_w_odd_abs",
    mechanism=(
        "Conviction-scaled resting odd-man dissent: the admitted "
        "triple_odd_oir_dur -- the trailing-300s share of rows where the "
        "ofi_15s z-sign and the touch-concentration z-velocity sign agree "
        "while the resting oir z-sign alone dissents, signed by the odd "
        "(oir) direction -- multiplied by |z_300(oir)| with no discrete "
        "cutoff. The odd layer's extremity measures how far stretched the "
        "resting book is from its own trailing norm while it stands alone "
        "against flow and touch: the more extreme the stale posture, the "
        "harder the snap-back when quoting catches up with flow. Weighting "
        "concentrates the signal on the most stretched odd-resting episodes "
        "rather than merely frequent ones. The value remains signed by the "
        "odd layer, so the hypothesis is NEGATIVE RankIC: extreme "
        "single-layer resting dissent fades in the opposite direction. "
        "Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12A direction 1: extremity weighting of the DECOMPOSED "
        "odd-man cells (round-11 admitted triple_odd_oir_dur, +0.1026 at "
        "60s) -- odd-layer |z_300| conviction scaling of the oir-odd cell."
    ),
    compute=compute,
)
