"""Explore-lane prototype spec (iter-003 R9, family R9C).

fbi_lead_x_ofi15_agree: the 15s deep-lead confirmed by FAST order flow --
the lead weighted by |z(ofi_15s)|, emitted only when the fast flow sign
matches the lead direction; zero on conflict.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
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
    """lead15 * |z(ofi_15s)| * 1[signs agree]; conflict rows 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    zof = _z(pl.col("ofi_15s"), W)
    agree = (lead15.sign() == zof.sign()).cast(pl.Float64)
    return part.select((lead15 * zof.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_ofi15_agree",
    mechanism=(
        "Reserve lead validated by live order flow: the 15s deep-lead "
        "factor weighted by the magnitude of regime-normalized fast "
        "order-flow imbalance (ofi_15s), emitted only when both carry "
        "the same sign, exactly zero on conflict. The lead says the "
        "deep book moved first; the gate asks whether the aggressive "
        "tape is NOW flowing the same way. When reserves led bid and "
        "the last 15s of order flow is also bid-heavy, the slow "
        "positioning and the fast execution stream are aligned -- the "
        "deep side is both first mover and current flow winner, and the "
        "move has immediate fuel. Weighting by |z(ofi_15s)| makes the "
        "signal scale with the strength of the confirming flow, so weak "
        "flow barely registers while a strong aligned burst doubles the "
        "lead. Conflict rows (reserves leading one way, flow hitting "
        "the other) are zeroed: that is the deep side being actively "
        "crossed, the continuation thesis broken."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, ofi_15s",
    inspiration=(
        "iter-003 R9-C family brief direction 13 (lead confirmed by "
        "fast order flow)."
    ),
    compute=compute,
)
