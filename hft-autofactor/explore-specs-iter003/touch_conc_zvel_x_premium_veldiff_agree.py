"""Explore-lane prototype spec (iter-003 R13, family R13B).

touch_conc_zvel_x_premium_veldiff_agree: the touch-concentration z-velocity
pulse weighted by |z_300(contemporaneous premium-vs-oir velocity
divergence)| and emitted only when the divergence shares the pulse sign.
The admitted fbi-veldiff form ported to the premium-dislocation lens.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
VEL = 5  # 5 x 3s rows = 15s velocity lookback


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
    """zvel * |veldiff z| gated on sharing the pulse sign; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zp = _z(pl.col("iopv_premium"), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)               # top-of-book regime z-velocity now
    vp = zp - zp.shift(VEL)               # premium-displacement z-velocity now
    div = _z(vp - vo, W)                  # premium-minus-oir velocity divergence
    zv = zc - zc.shift(VEL)               # touch-conc z-velocity (carrier)
    agree = (zv.sign() == div.sign()).cast(pl.Float64)
    return part.select((zv * div.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zvel_x_premium_veldiff_agree",
    mechanism=(
        "Dislocation racing with the pulse: the touch-concentration "
        "z-velocity (carrier) weighted by |z_300 of the CONTEMPORANEOUS "
        "divergence between the premium-displacement z-velocity and the "
        "oir z-velocity|, emitted ONLY when that divergence shares the "
        "pulse's sign; gate-failure rows are exactly zero. The admitted "
        "fbi-veldiff sibling validated the same-instant relative-speed "
        "condition on the deep book; this ports it to the nav layer -- "
        "the premium gap opening or closing one-sided FASTER than the "
        "top-of-book regime moves while an executable migration pulse "
        "fires. Arbitrage urgency arriving under the pulse (the "
        "dislocation itself accelerating in the pulse direction) means "
        "restoration flow must cross a wall that is migrating while the "
        "gap's own velocity compounds, so the pulse continues. "
        "Predicted positive RankIC at 15-300s."
    ),
    info_set="oir, iopv_premium, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13B direction (c): cautious extension of the single "
        "live velocity-difference form (touch_conc_zvel_x_fbi_"
        "veldiff_agree) to the premium-dislocation lens."
    ),
    compute=compute,
)
