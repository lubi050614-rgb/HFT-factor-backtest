"""Explore-lane prototype spec (iter-003 R11, family R11C).

touch_conc_zext_x_ofi_agree: EXTREME touch-concentration level (|z_300| >=
1.5) carrying its own sign, weighted by |z_300(ofi_15s)| and emitted only
when live order flow shares the extremity's sign. Extremity axis, not
velocity.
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
    """zc * |z_ofi15| gated on |zc|>=1.5 AND ofi sharing sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    zf = _z(pl.col("ofi_15s"), W)
    ext = (zc.abs() >= GATE).cast(pl.Float64)
    agree = (zc.sign() == zf.sign()).cast(pl.Float64)
    return part.select((zc * zf.abs() * ext * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zext_x_ofi_agree",
    mechanism=(
        "Flow-fed extreme queue-piling: the touch-concentration asymmetry "
        "z-score itself (level, NOT velocity) emitted ONLY when it is "
        "stretched beyond 1.5sigma and z_300(ofi_15s) shares the "
        "extremity's sign, weighted by |z_300(ofi_15s)|; sub-threshold or "
        "conflicting rows are exactly zero. An extreme one-sided touch can "
        "be transient display (the regime the admitted "
        "touch_conc_asym_1p5sig_revert_15s fades) or real commitment; the "
        "tie-breaker is whether the live order stream is FEEDING the "
        "extremity. Fresh book-delta flow arriving on the same side as an "
        "extreme executable pile marks execution-bound interest that "
        "continues in its own sign direction. Predicted positive RankIC at "
        "15-300s; warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, ofi_15s",
    inspiration=(
        "iter-003 R11C direction 4: extremity forms of the "
        "touch-concentration asymmetry -- the functional axis flipped from "
        "velocity to level, gated by ofi_15s agreement."
    ),
    compute=compute,
)
