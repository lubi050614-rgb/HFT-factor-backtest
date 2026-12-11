"""Explore-lane prototype spec (iter-003 R13, family R13B).

touch_conc_zvel_x_wdi_veldiff_agree: the touch-concentration z-velocity
pulse weighted by |z_300(contemporaneous wdi-vs-oir velocity divergence)|
and emitted only when the divergence shares the pulse sign. The admitted
fbi-veldiff form ported to the depth-weighted near-book lens.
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
    zw = _z(pl.col("wdi"), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)               # top-of-book regime z-velocity now
    vw = zw - zw.shift(VEL)               # depth-weighted z-velocity now
    div = _z(vw - vo, W)                  # wdi-minus-oir velocity divergence
    zv = zc - zc.shift(VEL)               # touch-conc z-velocity (carrier)
    agree = (zv.sign() == div.sign()).cast(pl.Float64)
    return part.select((zv * div.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zvel_x_wdi_veldiff_agree",
    mechanism=(
        "Near-book mass racing with the pulse: the touch-concentration "
        "z-velocity (carrier) weighted by |z_300 of the CONTEMPORANEOUS "
        "divergence between the depth-weighted imbalance z-velocity and "
        "the oir z-velocity|, emitted ONLY when that divergence shares "
        "the pulse's sign; gate-failure rows are exactly zero. The "
        "admitted fbi-veldiff sibling showed the relative-speed "
        "condition works when deep reserves outpace the top-of-book "
        "regime; this ports the same-instant divergence to the wdi "
        "lens -- the five-level queue MASS repositioning one-sided "
        "FASTER than the best-quote regime while an executable "
        "migration pulse fires. The whole near-book accelerating in "
        "the pulse direction at once is broad-based commitment arriving "
        "under the pulse, so the pulse continues. Predicted positive "
        "RankIC at 15-300s."
    ),
    info_set="oir, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13B direction (c): cautious extension of the single "
        "live velocity-difference form (touch_conc_zvel_x_fbi_"
        "veldiff_agree) to the depth-weighted lens."
    ),
    compute=compute,
)
