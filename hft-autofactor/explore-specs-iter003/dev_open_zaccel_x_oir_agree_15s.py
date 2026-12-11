"""Explore-lane prototype spec (iter-003 R9, family R9D).

dev_open_zaccel_x_oir_agree_15s: open-anchor z-ACCELERATION under the touch
agreement gate: the 15s z-acceleration of z_300(deviation-from-open) emitted
only when z_300(oir) points the same way, weighted by the touch-regime
extremity. Curvature of the anchored stretch confirmed by quoting intent.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
LAG15 = 5  # 5 x 3s rows = 15s step


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z * |z_oir| when sign(d2z)==sign(z_oir), else 0; warm-up null."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    z = _z(dev, W)
    dz = z - z.shift(LAG15)
    d2z = dz - dz.shift(LAG15)
    zg = _z(pl.col("oir"), W)
    agree = (d2z.sign() == zg.sign()).cast(pl.Float64)
    return part.select((d2z * zg.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_zaccel_x_oir_agree_15s",
    mechanism=(
        "Touch-regime-confirmed curvature of the open-anchor stretch: the "
        "15s z-acceleration of z_300(deviation-from-open bps), emitted only "
        "when the trailing-300s touch regime z_300(oir) leans the same way, "
        "weighted by the regime extremity. Round 6/7 made z-acceleration "
        "under agreement the richest template (oir_zaccel_ts_agree was the "
        "round-6 strongest); round 8 transferred the agree gate to anchor "
        "bases. Positive curvature of the open stretch WITH a bid-heavy "
        "book regime is the stretch actively steepening under quote-side "
        "fuel -- information still overcoming the opening anchor's pull -- "
        "while curvature against the regime (the fade signature) is zeroed "
        "for the divergence cell. The z-of-dev base keeps this in "
        "stretch-regime space (unusual vs recent) rather than raw-displacement "
        "space, distinct from the admitted dev_open_z_ofi_agree level-z gate "
        "by derivative order AND conditioner."
    ),
    info_set="mid_px, open_px, oir",
    inspiration=(
        "iter-003 R9D family brief direction 6: z-acceleration under "
        "agreement on the open anchor; round-6/7 zaccel template and the "
        "round-8 transfer of agree gates to anchor bases."
    ),
    compute=compute,
)
