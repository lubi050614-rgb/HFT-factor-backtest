"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_x_touchconc_vel_agree: premium LEVEL regime z gated by touch-concentration
z-velocity sign agreement -- stretched position plus active migration the same way.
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
    """zp * |15s z-velocity of touch concentration|, sign-agree gate."""
    zp = _z(pl.col("iopv_premium"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    agree = (zp.sign() == vc.sign()).cast(pl.Float64)
    return part.select((zp * vc.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_x_touchconc_vel_agree",
    mechanism=(
        "Position plus migration: z_300(iopv_premium) -- the premium LEVEL "
        "regime -- scaled by the magnitude of the touch-concentration "
        "asymmetry's 15s z-velocity, emitted ONLY when the migration points "
        "the same way as the position. A premium sitting high while queue "
        "size is actively piling onto the bid touch is a stretched position "
        "being actively defended at the executable level; the migration "
        "event says the defense is happening NOW, so the position extends "
        "before creation supply can respond (and symmetrically for low "
        "premium with ask-side piling). The level alone is in the dead "
        "class (bare premium z-states failed in early rounds) and the "
        "velocity alone is the admitted touch factor; the agree-gated "
        "product is a different object -- regime position CONDITIONED on "
        "fast executable-layer commitment. Value carries the position sign; "
        "rows where the touch is migrating against the position (the "
        "undermined-premium cell) or is inert are exactly zero."
    ),
    info_set="iopv_premium, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R9B direction 5: premium level regime x touch-layer "
        "migration sign agreement (position + migration), combining the "
        "dead-alone premium z-state with the live touch-concentration "
        "velocity."
    ),
    compute=compute,
)
