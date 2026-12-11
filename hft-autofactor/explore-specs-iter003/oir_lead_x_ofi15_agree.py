"""Explore-lane prototype spec (iter-003 R10, family R10B).

oir_lead_x_ofi15_agree: the reversed lead (touch imbalance leading the deep
book) with ofi_15s as confirmatory second leg -- emitted weighted by
|z_300(ofi_15s)| only when aggressive flow shares the reversed-lead sign.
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
    """rev_lead * |zof| gated on ofi sharing the gap sign; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    vo_lag = (zo - zo.shift(VEL)).shift(LEAD)  # touch z-velocity 15s ago
    vf = zf - zf.shift(VEL)                    # deep z-velocity now
    rev = _z(vo_lag - vf, W)                   # reversed lead gap
    agree = (rev.sign() == zof.sign()).cast(pl.Float64)
    return part.select((rev * zof.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_lead_x_ofi15_agree",
    mechanism=(
        "Flow-confirmed reversed lead: the admitted oir_lead_fbi_zvel_"
        "diff_15s construction (touch z-velocity 15s ago minus deep "
        "z-velocity now, the most orthogonal factor ever admitted) "
        "weighted by |z_300(ofi_15s)| and emitted only where the "
        "sustained aggressive-flow z shares the reversed-lead sign. "
        "The reversed lead scores touch-started-first: urgency at the "
        "executable tip pulling depth behind it. If recent aggressive "
        "order flow has been net one-sided in the SAME direction, the "
        "touch move was backed by real taking/lifting rather than quote "
        "flicker -- a consumption-led move with follow-through, "
        "predicted to preserve the parent's negative RankIC direction "
        "at 15-300s but concentrated in its validated subset. Rows "
        "where flow opposes the touch lead zero out: those are the "
        "unbacked front-runs most prone to snap-back, owned by no cell "
        "here."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R10B family brief: reversed lead with ofi_15s as "
        "confirmatory second leg sharing the sign."
    ),
    compute=compute,
)
