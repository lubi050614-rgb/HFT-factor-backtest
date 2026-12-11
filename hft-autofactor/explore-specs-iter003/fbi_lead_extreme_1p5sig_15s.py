"""Explore-lane prototype spec (iter-003 R9, family R9C).

fbi_lead_extreme_1p5sig_15s: hard 1.5sigma two-sided EXTREME gate on the
15s deep-lead series -- the lead is emitted only when its regime-normalized
magnitude exceeds 1.5sigma; sub-threshold rows are exactly zero.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
LEAD = 5   # 5 x 3s rows = 15s lead/lag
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
    """lead15 * 1[|lead15| >= 1.5]; two-sided gate; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    gate = (lead15.abs() >= THRESH).cast(pl.Float64)
    return part.select((lead15 * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_extreme_1p5sig_15s",
    mechanism=(
        "Only the loudest reserve leads: the 15s deep-lead factor, "
        "emitted only on rows where its regime-normalized magnitude "
        "exceeds 1.5sigma (two-sided hard gate), exactly zero below "
        "threshold. The admitted lead factor is live on average, but "
        "cross-level temporal order is noisy in the middle of its "
        "distribution, where a small lead can be quote churn rather than "
        "positioning. Restricting to 1.5sigma extremes isolates the "
        "episodes where the deep book is unmistakably ahead of (or "
        "behind) the touch -- large, deliberate reserve moves that "
        "either propagate forcefully (positive extreme) or flag a badly "
        "overrun touch (negative extreme). Rounds 6-7 established the "
        "1.5sigma two-sided gate as the live threshold (3sigma too "
        "sparse, 1sigma too noisy); this applies it to the lead series "
        "to concentrate the signal in its high-conviction tails."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9-C family brief direction 8 (1.5sigma extreme gate "
        "on the lead series); round-6/7 threshold sweep (1.5sigma live, "
        "3sigma dead)."
    ),
    compute=compute,
)
