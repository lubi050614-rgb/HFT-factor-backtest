"""Explore-lane prototype spec (iter-003 R10, family R10B).

fbi_lead_ts_agree_x_gap_extreme: the multi-lag agreement lead emitted only
when |lead15| >= 1.5 -- concentrating the ts_agree cell in the extreme
regime; all other rows exactly zero.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback
LEAD15 = 5   # 5 x 3s rows = 15s lag
LEAD60 = 20  # 20 x 3s rows = 60s lag
THRESH = 1.5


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
    """ts_agree * 1[|lead15| >= 1.5]; warm-up null, sub-threshold 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)
    vf_lag15 = (zf - zf.shift(VEL)).shift(LEAD15)
    vf_lag60 = (zf - zf.shift(VEL)).shift(LEAD60)
    lead15 = _z(vf_lag15 - vo, W)
    lead60 = _z(vf_lag60 - vo, W)
    lag_agree = (lead15.sign() == lead60.sign()).cast(pl.Float64)
    extreme = (lead15.abs() >= THRESH).cast(pl.Float64)
    return part.select(
        (lead15 * lead60.abs() * lag_agree * extreme).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_ts_agree_x_gap_extreme",
    mechanism=(
        "The multi-lag agreement cell concentrated in its tails: the "
        "admitted fbi_lead_ts_agree factor (15s-lag lead amplified by "
        "the 60s-lag lead magnitude when both lags share sign), emitted "
        "only on rows where the 15s lead itself exceeds 1.5sigma; all "
        "other rows exactly zero. The ts_agree factor is the strongest "
        "admitted lead form, but its mid-distribution rows mix genuine "
        "layered reserve programs with oscillating quote churn that "
        "happens to agree across lags by construction noise. "
        "Restricting to extreme lead magnitudes keeps only episodes "
        "where the deep book is unmistakably ahead (or behind) AND the "
        "agreement across lags is sustained at high amplitude -- the "
        "highest-conviction subset, predicted to preserve the parent's "
        "negative RankIC direction with stronger per-row signal across "
        "all horizons."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10B family brief: ts_agree emitted only when "
        "|lead15| >= 1.5 (concentrate the multi-lag cell in the extreme "
        "regime); 1.5sigma threshold from rounds 6-7."
    ),
    compute=compute,
)
