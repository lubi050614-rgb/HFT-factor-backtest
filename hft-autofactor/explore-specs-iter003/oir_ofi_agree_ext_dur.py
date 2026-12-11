"""Explore-lane prototype spec (iter-003 R11, family R11B).

oir_ofi_agree_ext_dur: extremity-weighted dual-flow agreement duration --
the trailing-300s oir/ofi sign-AGREEMENT share weighted by the SQUARED
magnitude of the more extreme layer, signed by the live order flow
(conviction-concentrated continuation).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND agreement share


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(ofi z) x conviction-weighted oir-vs-ofi agreement share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = (zo.sign() == zf.sign()).cast(pl.Float64)
    # squared extremity weight: tail conviction episodes dominate the average
    wmax = pl.max_horizontal(zo.abs(), zf.abs()) ** 2
    num = (agree * wmax).rolling_mean(window_size=W, min_samples=W)
    den = wmax.rolling_mean(window_size=W, min_samples=W)
    den_pos = pl.when(den > 0.0).then(den).otherwise(pl.lit(None, dtype=pl.Float64))
    share = (
        pl.when(den.is_not_null() & (den == 0.0))
        .then(pl.lit(0.0))
        .otherwise(num / den_pos)
    )
    return part.select((share * zf.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_ofi_agree_ext_dur",
    mechanism=(
        "Conviction-concentrated dual-flow continuation: the same agreement "
        "indicator as the admitted oir_ofi_agree_dur (resting oir z-sign "
        "equals live ofi_15s z-sign), but the trailing-300s share is "
        "weighted by the SQUARED magnitude of the more extreme of the two "
        "layers on each row (Herfindahl-style conviction concentration). "
        "The plain parent counts every agreed row equally, mixing strong "
        "committed trends with near-zero chop where both signs barely "
        "register; the squared extremity weighting isolates agreement "
        "episodes where demand is stacked hard on BOTH the posted book and "
        "the live stream at once -- the highest-conviction continuation "
        "regimes. The value keeps the live-flow sign. Predicted positive "
        "RankIC at 15-900s, with the extremity lens sharpening the trend-"
        "continuation economics of the admitted parent; warm-up null, never "
        "zero-filled."
    ),
    info_set="oir, ofi_15s",
    inspiration=(
        "iter-003 R11B direction 5: extremity-weighted counterpart of the "
        "admitted round-10 oir_ofi_agree_dur -- agreement share weighted by "
        "the squared magnitude of the more extreme layer."
    ),
    compute=compute,
)
