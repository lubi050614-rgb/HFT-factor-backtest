"""Explore-lane prototype spec (iter-003 R12, family R12D).

dev_open_zaccel_x_ofi15z_agree_15s: flow-regime-confirmed curvature of the
open-anchor stretch: the 15s z-acceleration of z_300(deviation-from-open)
emitted only when z_300(ofi_15s) points the same way, weighted by the
flow-regime extremity. The single-ofi leg of the conditioner ladder.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
LAG15 = 5    # 5 x 3s rows = 15s step


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z * |z_300(ofi_15s)| gated on sign agree, else 0; warm-up null."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    z = _z(dev, W)
    dz = z - z.shift(LAG15)
    d2z = dz - dz.shift(LAG15)
    zf = _z(pl.col("ofi_15s"), W)
    agree = (d2z.sign() == zf.sign()).cast(pl.Float64)
    return part.select((d2z * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_zaccel_x_ofi15z_agree_15s",
    mechanism=(
        "Flow-regime-confirmed curvature of the open-anchor stretch: the "
        "15s z-acceleration of z_300(deviation-from-open bps), emitted "
        "only when the trailing-300s book-delta flow regime z_300(ofi_15s) "
        "leans the same way as the curvature, weighted by the regime "
        "extremity. The library holds the oir-gated parent "
        "(dev_open_zaccel_x_oir_agree_15s) and the oir+ofi double-flow "
        "triple; the single ofi leg completes the conditioner ladder, "
        "testing whether aggressor-flow conviction alone confirms the "
        "steepening stretch. Positive curvature of the open stretch with "
        "sustained bid-side book-delta flow is information still "
        "overcoming the opening anchor's pull (continuation); "
        "fade-signature rows are exactly zero for the divergence cell. "
        "The value carries the curvature sign; predicted positive RankIC "
        "at 15-300s."
    ),
    info_set="mid_px, open_px, ofi_15s",
    inspiration=(
        "iter-003 R12D brief direction 12: premium-free anchor extension -- "
        "the single-ofi leg of the dev-open z-acceleration agree-gate "
        "ladder (oir leg and oir+ofi triple already admitted)."
    ),
    compute=compute,
)
