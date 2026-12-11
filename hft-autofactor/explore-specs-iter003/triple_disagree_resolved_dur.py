"""Explore-lane prototype spec (iter-003 R11, family R11B).

triple_disagree_resolved_dur: trailing 300s SHARE of rows where the three
layer signs are ALIGNED now but were in triple disagreement within the prior
30s -- the disagreement-regime resolution phase, signed by the touch.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND resolution share
LAG = 5  # 5 x 3s rows = 15s velocity lookback
K = 10   # 10 x 3s rows = 30s lookback for "recently disagreeing"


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
    """sign(touch vel) x trailing share of just-resolved triple regimes."""
    zv = _z(pl.col("iopv_velocity"), W)   # premium velocity layer
    zo = _z(pl.col("oir"), W)             # resting book regime layer
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)               # executable touch layer
    all_eq = (zv.sign() == zo.sign()) & (zv.sign() == vc.sign())
    disagree = (~all_eq).cast(pl.Float64)
    recent_dis = disagree.shift(1).rolling_max(window_size=K, min_samples=K)
    resolved = all_eq.cast(pl.Float64) * recent_dis
    share = resolved.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_disagree_resolved_dur",
    mechanism=(
        "Disagreement-regime resolution phase: the trailing-300s SHARE of "
        "rows where the three layer signs (premium velocity z, resting oir z, "
        "touch-concentration 15s z-velocity) are ALIGNED at the current row "
        "but were in triple disagreement somewhere in the prior 30s (10 rows) "
        "-- i.e. how much of the trailing window the market spent actively "
        "RESOLVING a cross-layer split, signed by the newly formed consensus "
        "direction of the executable touch. Where the admitted "
        "triple_disagree_dur measures unsettled dissonance, this isolates its "
        "complement regime: layers re-aligning after a split. Resolution of a "
        "multi-layer split is directional information -- the consensus that "
        "ends a minutes-long dissonance is the view the market committed to, "
        "so continuation in the consensus (touch) direction follows. "
        "Predicted positive RankIC, strongest at short horizons (15-300s) "
        "when the resolution is freshest; warm-up null, never zero-filled."
    ),
    info_set="iopv_velocity, oir, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R11B direction 2: disagree-to-agree resolution of the "
        "admitted round-10 triple_disagree_dur regime -- duration of the "
        "re-alignment phase after a cross-layer split, signed by the touch."
    ),
    compute=compute,
)
