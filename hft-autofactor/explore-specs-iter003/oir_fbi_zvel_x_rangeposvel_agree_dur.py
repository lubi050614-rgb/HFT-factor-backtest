"""Explore-lane prototype spec (iter-003 R15, family R15D).

oir_fbi_zvel_x_rangeposvel_agree_dur: three-layer coherence duration with the
anchor as third lens -- trailing share of rows where the touch z-velocity,
the full-book z-velocity AND the day-range-position velocity z all point the
same way, emitted while the triple coherence holds, signed by the touch
direction.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND agreement share
LAG = 5      # 5 x 3s rows = 15s velocity lookback
EPS = 1e-12  # flat-day guard for the range position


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


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(touch vel) x trailing share of triple-agree rows, gated on now."""
    zo, zf = _z(pl.col("oir"), W), _z(_fullbook_imb(), W)
    zrv = _z(_range_pos().diff(LAG), W)
    vo, vf = zo - zo.shift(LAG), zf - zf.shift(LAG)
    tri = ((vo.sign() == vf.sign()) & (vo.sign() == zrv.sign())).cast(pl.Float64)
    share = tri.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vo.sign() * tri).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_x_rangeposvel_agree_dur",
    mechanism=(
        "Book coherence with a price expression: the trailing-300s share "
        "of rows where the touch z-velocity (oir z diff 5), the "
        "full-book z-velocity (fbi z diff 5) AND the z-scored 15s "
        "day-range-position velocity all point the SAME way, signed by "
        "the touch direction and emitted only while the triple coherence "
        "holds right now; conflict rows exactly zero. The admitted "
        "oir_fbi_zvel_agree carrier measures two-layer book coherence "
        "(touch tip migrating with the deep queue); this cell adds the "
        "near-orthogonal anchor dimension as third lens -- coherence "
        "whose direction the print is simultaneously travelling toward "
        "is book commitment converting into displacement, the strongest "
        "continuation cell of the coherence family, while book "
        "coherence against the print's travel is an unexpressed "
        "positioning. Coverage differs from both the two-layer parent "
        "and the pure anchor triples by the joined row set. Predicted "
        "POSITIVE RankIC in the touch direction at 15-300s; warm-up "
        "null."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R15D brief direction (b): rangeposvel as lens -- "
        "rangeposvel x fbi zvel agree interaction (anchor-confirmed "
        "two-layer book coherence duration)."
    ),
    compute=compute,
)
