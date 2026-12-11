"""Explore-lane prototype spec (iter-003 R11, family R11C).

touch_conc_zext_x_premium_agree: EXTREME touch-concentration level
(|z_300| >= 1.5) carrying its own sign, weighted by |z_300(iopv_premium)|
and emitted only when z_300(iopv_velocity) shares the extremity's sign.
Extremity axis under the premium regime.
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
    """zc * |z_prem| gated on |zc|>=1.5 AND prem-vel sharing sign; else 0.0."""
    zc = _z(_touch_conc_asym(), W)
    zp = _z(pl.col("iopv_premium"), W)
    zvel_p = _z(pl.col("iopv_velocity"), W)
    ext = (zc.abs() >= GATE).cast(pl.Float64)
    agree = (zc.sign() == zvel_p.sign()).cast(pl.Float64)
    return part.select((zc * zp.abs() * ext * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zext_x_premium_agree",
    mechanism=(
        "Premium-backed extreme queue-piling: the touch-concentration "
        "asymmetry z-score itself (level, NOT velocity) emitted ONLY when "
        "it is stretched beyond 1.5sigma and z_300(iopv_velocity) shares "
        "the extremity's sign, weighted by |z_300(iopv_premium)|; "
        "sub-threshold or conflicting rows are exactly zero. An extreme "
        "executable pile that sits with a premium gap BOTH displaced and "
        "still moving the same way is the costliest display to maintain "
        "against: AP restoration must cross that wall while the gap "
        "widens, so the extremity continues in its own sign direction. "
        "Lineage: the R11C extremity axis under the premium-regime recipe "
        "of the admitted touch_conc_zvel_x_premium_agree. Predicted "
        "positive RankIC at 15-300s; warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, iopv_premium, iopv_velocity",
    inspiration=(
        "iter-003 R11C direction 4: extremity forms of the "
        "touch-concentration asymmetry -- level axis gated by the "
        "premium-regime agreement leg."
    ),
    compute=compute,
)
