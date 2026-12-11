"""Explore-lane prototype spec (iter-003 R7C, family R7C).

microprice_dev_zsnap_extreme_15s: SNAP-extremity product on the microprice
deviation. The 4th difference of z (15s snap) weighted by |z|. Tests the
derivative ladder on the pressure-gradient base.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity, acceleration, jerk, snap


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """d4z * |z| where d4z = 15s snap of z (diff of the jerk).

    Warm-up rows null (z warm-up propagates through four shifts).
    """
    z = _z(pl.col("microprice_dev"), W)
    dz = z - z.shift(LAG)        # 15s velocity of z
    d2z = dz - dz.shift(LAG)     # 15s acceleration of z
    d3z = d2z - d2z.shift(LAG)   # 15s jerk of z (3rd derivative)
    d4z = d3z - d3z.shift(LAG)   # 15s snap of z (4th derivative)
    return part.select((d4z * z.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="microprice_dev_zsnap_extreme_15s",
    mechanism=(
        "Snap-weighted microprice-pressure stretch: the 15s snap of "
        "z_300(microprice_dev) -- the 4th difference -- weighted by |z|. "
        "The snap (d4z) fires only when the jerk itself changes -- a "
        "discontinuity in the curvature-break pattern of the microprice "
        "pressure gradient. The microprice deviation is the pressure-"
        "weighted pull away from the mid; its snap isolates the rarest "
        "meta-regime breaks: moments where the pattern of pressure-"
        "gradient acceleration breaks itself broke. Against a stretched "
        "pressure regime (high |z|), this marks a quantized transition "
        "in how aggressively market makers are pulling the touch -- not "
        "just 'the pull intensified' or 'the intensification broke' but "
        "'the pattern of breaks itself shifted.' Economically distinct "
        "from the oir and fullbook_imb snap variants: microprice_dev "
        "captures size-weighted pressure, not pure book-shape imbalance. "
        "Sparser and more selective than jerk; tests whether the "
        "derivative ladder extends productively on the pressure-gradient "
        "base."
    ),
    info_set="microprice_dev",
    inspiration=(
        "iter-003 R7C family brief: the 4th derivative (snap) applied to "
        "microprice_dev, testing whether high-order discontinuities in "
        "the pressure gradient carry incremental signal."
    ),
    compute=compute,
)
