"""Explore-lane prototype spec (iter-003 round 15, family R15C).

oir_fbi_zvel_agree_meanrun_w_oir_abs_150s: WEIGHTED-DUR window scan -- the
admitted oir-belief-weighted meanrun carrier with the episode aggregation
window shrunk to 150s (50 rows); regime z held at 300s. Recent episode
structure under the same weighting.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing z window
W2 = 50   # 50 x 3s rows = 150s episode aggregation window
LAG = 5   # 5 x 3s rows = 15s velocity lookback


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
    """sign(touch vel) x |z_300(oir)| x mean episode length over 150s."""
    zo = _z(pl.col("oir"), W)
    zb = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)   # touch (oir) z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vo.sign() == vb.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W2, min_samples=W2)
    den = starts.rolling_sum(window_size=W2, min_samples=W2)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return part.select((mean_run * vo.sign() * zo.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_agree_meanrun_w_oir_abs_150s",
    mechanism=(
        "Recent-episode structure under the admitted belief weighting: the "
        "champion weighted-dur carrier -- mean length of touch/deep "
        "velocity-agreement episodes weighted by |z_300(oir)|, signed by "
        "the touch velocity -- with the episode AGGREGATION window shrunk "
        "from 300s to 150s while the regime z stays at 300s. The 150s "
        "window isolates episodes that are forming or freshly broken right "
        "now rather than averaged over five minutes: agreement currently "
        "unbroken under a tilted regime is forming commitment, not yet an "
        "established regime, and the marginal information in episode "
        "length is freshest at this scale. This is the aggregation-window "
        "knob of the weighted DUR form -- a different knob from the raw "
        "meanrun windows that died. Predicted positive RankIC at 15-300s; "
        "rho against the admitted 300s weighted champion is the main "
        "death channel. Warm-up null, never zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R15C brief direction (b): weighted-dur window scan -- "
        "the admitted w_oir_abs form at a 150s episode aggregation "
        "window."
    ),
    compute=compute,
)
