"""Explore-lane prototype spec (iter-003 round 16, family R16C).

oir_wdi_zvel_agree_meanrun_w_wdi_abs: BELIEF-WEIGHT SIDE swap on the oir x
wdi port -- mean length of trailing-300s oir-vs-wdi z-velocity agreement
episodes, signed by the oir velocity and weighted by |z_300(wdi)| instead
of the admitted port's |z_300(oir)|. Which layer's conviction matters more?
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
    """sign(oir vel) x |z_300(wdi)| x mean oir/wdi episode length (rows)."""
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
    return part.select((mean_run * vo.sign() * zw.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_wdi_zvel_agree_meanrun_w_wdi_abs",
    mechanism=(
        "Belief-weight side swap on the admitted visible-book port: the "
        "mean length of trailing-300s episodes where the touch (oir) "
        "z-velocity and the 5-level depth-weighted (wdi) z-velocity point "
        "the same way, signed by the touch velocity, weighted by "
        "|z_300(wdi)| instead of the admitted port's |z_300(oir)|. The "
        "weight-side question: does the DEPTH STACK's own stretch or the "
        "TOUCH regime's own stretch better certify a visible-book "
        "coherence episode? Weighting by the depth layer concentrates "
        "conviction on episodes formed while the displayed 5-level book "
        "is itself unusually one-sided -- coherence backed by a stretched "
        "depth stack rather than a stretched executable touch. On the "
        "oir_fbi base the w_fbi_abs variant tested the same question for "
        "the deep layer; here the partner layer is the visible depth "
        "aggregate itself. Predicted positive RankIC at 15-900s; rho "
        "against the admitted w_oir_abs port parent (the two weights are "
        "correlated through the wdi~=oir proxy) is the primary death "
        "channel. Warm-up null, never zero-filled."
    ),
    info_set="oir, wdi",
    inspiration=(
        "iter-003 R16C brief direction 2: oir_wdi port with w_wdi_abs "
        "weighting instead of w_oir_abs -- which side's belief matters "
        "more on the visible-book internal pair?"
    ),
    compute=compute,
)
