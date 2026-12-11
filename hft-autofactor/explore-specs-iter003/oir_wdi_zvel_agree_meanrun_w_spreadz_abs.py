"""Explore-lane prototype spec (iter-003 round 16, family R16C).

oir_wdi_zvel_agree_meanrun_w_spreadz_abs: SPREAD-REGIME conditioning on the
oir x wdi port -- mean length of trailing-300s oir-vs-wdi z-velocity
agreement episodes, signed by the oir velocity and weighted by
|z_300(quoted_spread_ticks)|. The ret>1 OOS-enhancement axis.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mean run
LAG = 5  # 5 x 3s rows = 15s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(oir vel) x |z_300(spread)| x mean oir/wdi episode length."""
    zo = _z(pl.col("oir"), W)
    zw = _z(pl.col("wdi"), W)
    vo = zo - zo.shift(LAG)   # touch (oir) z-velocity
    vw = zw - zw.shift(LAG)   # 5-level depth-weighted z-velocity
    g = (vo.sign() == vw.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((mean_run * vo.sign() * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_wdi_zvel_agree_meanrun_w_spreadz_abs",
    mechanism=(
        "Spread-regime conditioning on the admitted visible-book port: the "
        "mean length of trailing-300s episodes where the touch (oir) "
        "z-velocity and the 5-level depth-weighted (wdi) z-velocity point "
        "the same way, signed by the touch velocity, weighted by "
        "|z_300(quoted_spread_ticks)| -- the one live weighting axis "
        "through R3/R4/R13/R14/R15, whose spreadz-weighted members kept "
        "showing retention > 1 OOS enhancement (1.84 peak in R15). "
        "Visible-book coherence episodes formed under an UNUSUAL spread "
        "state carry extra information: an unusually WIDE quote marks "
        "stressed, adverse-selection-prone quoting where keeping touch "
        "and depth stack jointly one-directional is expensive to "
        "maintain; an unusually TIGHT quote marks competitive urgency; "
        "constant-spread windows map to neutral zero, concentrating the "
        "signal in rare-spread episodes. Predicted positive RankIC at "
        "15-300s; sparsity under the |mean IC| >= 0.03 floor and rho "
        "against the admitted w_oir_abs port parent are the main death "
        "channels. Warm-up null, never zero-filled."
    ),
    info_set="oir, wdi, quoted_spread_ticks",
    inspiration=(
        "iter-003 R16C brief direction 3: oir_wdi port x spreadz -- "
        "spread-z conditioning keeps showing ret>1 OOS enhancement."
    ),
    compute=compute,
)
