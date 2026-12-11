"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead_premiumlevel_quad_agree_meanrun_300s: episode-quality substrate --
the MEAN length of consecutive premiumlevel quad-agreement episodes in the
trailing 300s window, signed by the lead direction (sustained stretched-gap
backing vs flicker overlap).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window AND mean-run window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s lead/lag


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
    """sign(lead) x mean length of premiumlevel quad-agree episodes (rows)."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    g = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zp.sign())
    ).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return part.select((mean_run * lead15.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_agree_meanrun_300s",
    mechanism=(
        "Episode quality of stretched-gap backing: the MEAN length of "
        "consecutive agreement episodes of the admitted premiumlevel "
        "quad gate (lead sign shared by oir, ofi_15s and "
        "z_300(iopv_premium)) inside the trailing 300s -- agree-row "
        "count divided by episode-start count, signed by the current "
        "lead direction. Because the premium LEVEL z-score moves "
        "slowly, long agreement episodes are the natural signature of a "
        "genuinely queued backed-extension regime -- reserves stay "
        "ahead while the gap stays stretched the same way for minutes "
        "-- while flicker episodes are touch churn briefly overlapping "
        "a static anchor. Mean run length separates persistent backing "
        "from incidental overlap: the R13 meanrun carrier logic on the "
        "slowest premium gate, where episode quality should be most "
        "informative. Predicted positive RankIC at 15-900s in the lead "
        "direction; warm-up null, never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium"
    ),
    inspiration=(
        "iter-003 R14B brief directions (a)+(e): episode mean-run of the "
        "premium quad agreement on the admitted premiumlevel base -- the "
        "slow level leg makes run length the natural episode-quality "
        "carrier."
    ),
    compute=compute,
)
