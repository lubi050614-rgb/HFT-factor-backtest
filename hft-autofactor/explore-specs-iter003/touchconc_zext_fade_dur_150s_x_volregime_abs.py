"""Explore-lane prototype spec (iter-003 round 17, family R17C).

touchconc_zext_fade_dur_150s_x_volregime_abs: VOLATILITY-REGIME lens on the
negative-sign fade duration carrier -- trailing-150s share of rows in the
touchconc fade state, signed opposite the current z-direction and weighted by
|z_300(rv_300s)|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 50     # 50 x 3s rows = 150s trailing peak AND share window
GATE = 1.5  # |z_300| extremity the recent peak must have reached
DROP = 1.0  # |z_300| decay below that peak marking the fade state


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
    """(-sign(z)) x fade share150 x |rv z|."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zv = _z(pl.col("rv_300s"), W)
    return part.select((share * (-zc.sign()) * zv.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_dur_150s_x_volregime_abs",
    mechanism=(
        "Volatility-regime lens on the negative-sign fade lineage: the "
        "admitted touchconc_zext_fade_dur_150s (trailing-150s share of "
        "rows in the fade state -- the recent 150s peak of "
        "|z_300(touch-conc asymmetry)| reached >= 1.5sigma and the "
        "current magnitude sits >= 1.0sigma below that peak -- signed "
        "OPPOSITE the current z-direction) weighted by "
        "|z_300(rv_300s)|. The fade family is the negative-sign "
        "contrarian lineage, and R16D showed the volregime lens is the "
        "strongest fifth-layer weight on negative-sign dur carriers "
        "(beating lead-abs at rho 0.9441). Realized variance is a pure "
        "magnitude axis near-ORTHOGONAL to the book construction of the "
        "fade share. A sustained withdrawal regime holding through "
        "stretched volatility is exhaustion being retired under "
        "turbulence (reversion pressure concentrated), and one holding "
        "through compressed vol is quiet unwinding; either non-routine "
        "vol state should sharpen the fade-continuation-of-reversal, "
        "while vol-neutral windows carry near-zero weight. Predicted "
        "NEGATIVE RankIC at 15-300s under the opposite-sign convention; "
        "dedup rho against the unweighted fade_dur parent is the primary "
        "death channel. Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, rv_300s",
    inspiration=(
        "iter-003 R17C brief direction 1: volregime lens transplant to "
        "the negative-sign fade dur series -- touchconc base at its "
        "150s sweet window."
    ),
    compute=compute,
)
