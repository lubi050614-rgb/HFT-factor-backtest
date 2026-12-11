"""Explore-lane prototype spec (iter-003 R11, family R11B).

triple_odd_oir_dur: trailing 300s SHARE of rows where the resting oir layer
is the SINGLE odd layer out against agreeing ofi and touch-concentration
layers, signed by the odd (oir) direction.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND odd-man share
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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
    """sign(odd oir) x trailing share of rows where oir is the odd layer."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    odd = ((sf == st) & (so != sf)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * so).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_odd_oir_dur",
    mechanism=(
        "Which layer's dissent carries the information -- resting-book odd "
        "man: the trailing-300s SHARE of rows where ofi_15s z-sign and "
        "touch-concentration z-velocity sign AGREE with each other while the "
        "resting oir z-sign alone points the other way, signed by the odd "
        "(oir) direction. Here both the live order stream and the executable "
        "touch migration point one way and only the resting inventory "
        "dissents: with the two fastest, costliest-to-fake layers aligned, "
        "the resting book's opposite posture is stale quoting left behind by "
        "flow, and the resolution runs WITH flow/touch -- AGAINST the odd "
        "resting layer. The value is signed by the odd layer, so the "
        "hypothesis is NEGATIVE RankIC: sustained single-layer resting "
        "dissent fades in the opposite direction. Decomposes the admitted "
        "aggregate triple disagreement by WHICH layer dissents; warm-up "
        "null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R11B direction 3: per-layer signed decomposition of the "
        "round-10 triple disagreement regime -- the oir-odd cell, signed by "
        "the dissenting layer itself."
    ),
    compute=compute,
)
