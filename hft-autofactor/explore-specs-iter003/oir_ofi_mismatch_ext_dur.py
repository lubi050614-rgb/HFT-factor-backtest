"""Explore-lane prototype spec (iter-003 R11, family R11B).

oir_ofi_mismatch_ext_dur: extremity-weighted resting-vs-live mismatch
duration -- the trailing-300s oir/ofi sign-mismatch share weighted by the
SQUARED magnitude of the more extreme layer, signed by the live order flow.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mismatch share


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(ofi z) x conviction-weighted oir-vs-ofi mismatch share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (zo.sign() != zf.sign()).cast(pl.Float64)
    # squared extremity weight: tail conviction episodes dominate the average
    wmax = pl.max_horizontal(zo.abs(), zf.abs()) ** 2
    num = (mm * wmax).rolling_mean(window_size=W, min_samples=W)
    den = wmax.rolling_mean(window_size=W, min_samples=W)
    den_pos = pl.when(den > 0.0).then(den).otherwise(pl.lit(None, dtype=pl.Float64))
    share = (
        pl.when(den.is_not_null() & (den == 0.0))
        .then(pl.lit(0.0))
        .otherwise(num / den_pos)
    )
    return part.select((share * zf.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_ofi_mismatch_ext_dur",
    mechanism=(
        "Conviction-concentrated stale-quotes regime: the trailing-300s share "
        "of rows where the resting oir z-sign and the live ofi_15s z-sign "
        "disagree (as in the admitted oir_ofi_mismatch_dur), but weighted by "
        "the SQUARED magnitude of the more extreme of the two layers on each "
        "row (Herfindahl-style conviction concentration). The plain parent "
        "counts every disagreement equally; here a mismatch row where live "
        "flow is 3 sigma out of regime dominates a row where both layers "
        "hover near zero quadratically, so the series measures how extreme "
        "the resting-vs-live split is, not merely how frequent. Extreme, "
        "persistent splits are the stalest quotes, and resolution follows "
        "the live order stream that is actually trading, so the value keeps "
        "the ofi sign. Predicted positive RankIC at 15-900s; warm-up null, "
        "never zero-filled."
    ),
    info_set="oir, ofi_15s",
    inspiration=(
        "iter-003 R11B direction 1: extremity-weighted durations applied to "
        "the admitted round-10 resting-vs-live pair oir_ofi_mismatch_dur -- "
        "mismatch share weighted by the squared magnitude of the more "
        "extreme layer."
    ),
    compute=compute,
)
