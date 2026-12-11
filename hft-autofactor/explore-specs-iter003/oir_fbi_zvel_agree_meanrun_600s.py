"""Explore-lane prototype spec (iter-003 round 14, family R14D).

oir_fbi_zvel_agree_meanrun_600s: SCALE sensitivity of the admitted meanrun
carrier -- same agree-rows / episode-starts construction on the touch/deep
z-velocity coherence gate, but the episode aggregation window is 600s
(200 rows) instead of 300s, with the regime z held at the standard 300s.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

WZ = 100    # 100 x 3s rows = 300s trailing z window (standard regime)
WRUN = 200  # 200 x 3s rows = 600s episode aggregation window
LAG = 5     # 5 x 3s rows = 15s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid - total_ask)/(total_bid + total_ask); null on empty book."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(touch vel) x mean agreement episode length over 600s window."""
    zo = _z(pl.col("oir"), WZ)
    zb = _z(_fullbook_imb(), WZ)
    vo = zo - zo.shift(LAG)   # touch (oir) z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vo.sign() == vb.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=WRUN, min_samples=WRUN)
    den = starts.rolling_sum(window_size=WRUN, min_samples=WRUN)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return part.select((mean_run * vo.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_agree_meanrun_600s",
    mechanism=(
        "Slow-scale episode quality of two-layer book coherence: the MEAN "
        "length of touch/deep velocity-agreement episodes inside a "
        "trailing 600s window (agree-row count divided by episode-start "
        "count), signed by the touch velocity, with the regime z kept at "
        "the standard 300s. The admitted carrier aggregates episodes over "
        "300s; the ten-minute window measures EPISODE MEMORY across "
        "regime shifts -- whether coherence episodes survive long enough "
        "to outlast the z-window that spawned them. Long mean episodes at "
        "this scale are structural commitments persisting through "
        "multiple quoting regimes, the slowest duration read of the "
        "substrate. Note: this is a 600s aggregation window for an "
        "episode STATISTIC, not a 600s extreme-state persistence share "
        "(the latter is absorbed by fast families and stays dead). "
        "Predicted positive RankIC at 60-900s; warm-up null, never "
        "zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R14D brief direction (b): meanrun scale sensitivity -- "
        "the admitted oir_fbi_zvel_agree_meanrun_300s at a 600s episode "
        "aggregation window (allowed episode-statistic aggregation)."
    ),
    compute=compute,
)
