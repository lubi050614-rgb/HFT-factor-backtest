"""Explore-lane prototype spec (iter-003 R12, family R12B).

touchconc_zext_oir_agree_dur: trailing 300s SHARE of rows where
|z_300(touch-conc asymmetry)| >= 1.5 AND oir shares the extremity's sign,
signed by the extremity direction -- duration analog of the admitted
touch_conc_zext_x_oir_agree pulse (flow-confirmed extremity sustained).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND confirmed-extreme share
GATE = 1.5  # |z_300(touch-conc asymmetry)| extremity threshold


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
    """sign(touch z) x trailing share of oir-confirmed |z|>=1.5 rows."""
    zc = _z(_touch_conc_asym(), W)
    zo = _z(pl.col("oir"), W)
    ext = ((zc.abs() >= GATE) & (zc.sign() == zo.sign())).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_oir_agree_dur",
    mechanism=(
        "Sustained confirmed extremity is a regime: the trailing-300s "
        "share of rows where |z_300(touch-concentration asymmetry)| >= "
        "1.5 AND z_300(oir) shares the extremity's sign, signed by the "
        "extremity direction; warm-up null, never zero-filled. The "
        "admitted touch_conc_zext_x_oir_agree owns the instantaneous "
        "confirmed-extreme pulse; this is its duration analog -- how "
        "much of the last five minutes the touch has been BOTH stretched "
        "AND regime-backed. Minutes of flow-confirmed extremity cannot "
        "be a spoof cycle: spoofed size flickers and is pulled within "
        "seconds, while a stretch that persists with the quoting regime "
        "leaning under it is real stacked interest, so the signed "
        "direction continues. Predicted positive RankIC at 15-900s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir",
    inspiration=(
        "iter-003 R12B direction 4: oir-confirmed extremity persistence "
        "-- the duration counterpart of the admitted confirmed-extreme "
        "pulse."
    ),
    compute=compute,
)
