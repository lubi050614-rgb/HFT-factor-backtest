"""Explore-lane prototype spec (iter-003 R11, family R11C).

touch_conc_zext_x_oir_agree: EXTREME touch-concentration level (|z_300| >=
1.5) carrying its own sign, weighted by |z_300(oir)| and emitted only when
oir shares the extremity's sign. Extremity axis, not velocity.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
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
    """zc * |z_oir| gated on |zc|>=1.5 AND oir sharing sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    zo = _z(pl.col("oir"), W)
    ext = (zc.abs() >= GATE).cast(pl.Float64)
    agree = (zc.sign() == zo.sign()).cast(pl.Float64)
    return part.select((zc * zo.abs() * ext * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zext_x_oir_agree",
    mechanism=(
        "Flow-confirmed extreme queue-piling: the touch-concentration "
        "asymmetry z-score itself (level, NOT velocity) emitted ONLY when "
        "it is stretched beyond 1.5sigma and z_300(oir) shares the "
        "extremity's sign, weighted by |z_300(oir)|; sub-threshold or "
        "conflicting rows are exactly zero. The admitted "
        "touch_conc_asym_1p5sig_revert_15s bets that UNCONFIRMED extremes "
        "are transient display that decays; this is the complementary "
        "real-vs-spoof split: an extreme one-sided touch with the resting "
        "quoting regime leaning the SAME way is committed, execution-bound "
        "piling rather than a spoof to be pulled, so the extremity "
        "CONTINUES in its own sign direction. Round-6 established 1.5sigma "
        "as the live extremity threshold. Predicted positive RankIC at "
        "15-300s; warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir",
    inspiration=(
        "iter-003 R11C direction 4: extremity forms of the "
        "touch-concentration asymmetry -- the functional axis flipped from "
        "velocity to level, gated by oir agreement."
    ),
    compute=compute,
)
