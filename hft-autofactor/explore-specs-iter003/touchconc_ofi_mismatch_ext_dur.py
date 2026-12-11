"""Explore-lane prototype spec (iter-003 R11, family R11B).

touchconc_ofi_mismatch_ext_dur: extremity-weighted touch-vs-flow mismatch
duration -- the trailing-300s touch-concentration/ofi sign-mismatch share
weighted by the SQUARED magnitude of the more extreme layer, signed by the
executable touch.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mismatch share
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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
    """sign(touch vel) x conviction-weighted touch-vs-ofi mismatch share."""
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (vc.sign() != zf.sign()).cast(pl.Float64)
    # squared extremity weight: tail conviction episodes dominate the average
    wmax = pl.max_horizontal(vc.abs(), zf.abs()) ** 2
    num = (mm * wmax).rolling_mean(window_size=W, min_samples=W)
    den = wmax.rolling_mean(window_size=W, min_samples=W)
    den_pos = pl.when(den > 0.0).then(den).otherwise(pl.lit(None, dtype=pl.Float64))
    share = (
        pl.when(den.is_not_null() & (den == 0.0))
        .then(pl.lit(0.0))
        .otherwise(num / den_pos)
    )
    return part.select((share * vc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_ofi_mismatch_ext_dur",
    mechanism=(
        "Conviction-concentrated executable-vs-flow split: the trailing-300s "
        "share of rows where the touch-concentration 15s z-velocity sign and "
        "the ofi_15s z-sign disagree (as in the admitted "
        "touchconc_ofi_mismatch_dur), weighted by the SQUARED magnitude of "
        "the more extreme of the two layers on each row (Herfindahl-style "
        "conviction concentration). Weighting concentrates the average "
        "quadratically on the episodes where the displayed touch migration "
        "is far out on its own while live order deltas stream the other way "
        "-- the most unsupported, most pullable touch postures. The "
        "executable touch is the costliest layer to maintain and leads "
        "resolution, so the value keeps the touch sign. This measures the "
        "EXTREMITY of the touch-vs-flow split regime rather than its raw "
        "frequency, which is what the admitted parent counts. Predicted "
        "positive RankIC at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R11B direction 1: extremity-weighted durations applied to "
        "the admitted round-10 touch-vs-flow pair touchconc_ofi_mismatch_dur "
        "(4 horizons) -- mismatch share weighted by the squared magnitude of "
        "the more extreme layer."
    ),
    compute=compute,
)
