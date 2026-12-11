"""Explore-lane prototype spec (iter-003 R10, family R10A).

dev_open_zaccel_x_oir_x_ofi_triple_15s: dual-flow-confirmed curvature of the
open-anchor stretch -- the 15s z-acceleration of z_300(deviation-from-open)
gated on z_300(oir) AND z_300(ofi_15s) both agreeing. Upgrade of the
admitted dev_open_zaccel_x_oir_agree_15s.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
LAG15 = 5  # 5 x 3s rows = 15s step for velocity and acceleration


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z * |z_oir| * |z_ofi15| gated on all three sharing sign; warm-up null."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    z = _z(dev, W)
    dz = z - z.shift(LAG15)
    d2z = dz - dz.shift(LAG15)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = ((d2z.sign() == zo.sign()) & (d2z.sign() == zf.sign())).cast(pl.Float64)
    return part.select((d2z * zo.abs() * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_zaccel_x_oir_x_ofi_triple_15s",
    mechanism=(
        "Dual-flow-confirmed curvature of the open-anchor stretch: the 15s "
        "z-acceleration of z_300(deviation-from-open bps), emitted only when "
        "the slow book regime z_300(oir) AND the fast book-delta flow "
        "z_300(ofi_15s) both lean the same way as the curvature, weighted by "
        "both extremities. Round 9 admitted the single-gate parent "
        "dev_open_zaccel_x_oir_agree_15s (+0.1504 at 15s); this is its "
        "double-confirmation upgrade under the recipe that produced round "
        "9's superseding entries. Positive curvature of the open stretch "
        "with BOTH flow lenses concurring is the stretch actively steepening "
        "under quote-side fuel AND fresh aggressor flow -- information still "
        "overcoming the opening anchor's pull -- while fade signatures "
        "(curvature against either leg) are exactly zero for the divergence "
        "cell. The value carries the curvature sign; predicted positive "
        "RankIC at 15-300s."
    ),
    info_set="mid_px, open_px, oir, ofi_15s",
    inspiration=(
        "iter-003 R10A family brief direction 4: dual-flow-gate upgrade of "
        "the admitted dev_open_zaccel_x_oir_agree_15s; round-9 "
        "double-confirmation recipe applied to the open anchor's curvature."
    ),
    compute=compute,
)
