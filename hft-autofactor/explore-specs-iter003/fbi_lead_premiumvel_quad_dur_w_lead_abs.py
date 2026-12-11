"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead_premiumvel_quad_dur_w_lead_abs: duration analog of the admitted
premiumvel quad -- trailing share of rows where the full four-layer
premium-velocity agreement holds, signed by the lead and weighted by
|lead15| (sustained coherent arbitrage-side-confirmed lead regime).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window AND gate-state share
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
    """sign(lead) x |lead| x trailing share of premiumvel quad-agree rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zpv.sign())
    ).fill_null(False).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * lead15.sign() * lead15.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumvel_quad_dur_w_lead_abs",
    mechanism=(
        "Sustained premium-velocity-confirmed reserve lead: the duration "
        "analog of the admitted fbi_lead x oir x ofi x premiumvel quad "
        "(R13, t 21.1) -- trailing-300s SHARE of rows where the 15s "
        "deep-lead gap sign is simultaneously shared by the oir regime, "
        "the ofi_15s flow and z_300(iopv_velocity), signed by the lead "
        "and weighted by |lead15|. The pulse cell fires on isolated "
        "coherent rows; this asks whether MINUTES of unbroken four-layer "
        "coherence -- reserves persistently ahead while the ETF-vs-NAV "
        "gap keeps drifting the same way -- is a structural propagation "
        "regime that AP creation accommodates only slowly, with "
        "continuation conviction scaling with the lead magnitude. "
        "Duration substrate on a freshly-admitted gate is the project's "
        "most reliable upgrade path. Predicted positive RankIC at "
        "15-300s in the lead direction; warm-up null, never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_velocity"
    ),
    inspiration=(
        "iter-003 R14B brief direction (a): duration forms of the "
        "premium quad bases -- trailing share of the full quad agreement "
        "on the admitted premiumvel quad, following the fbi_lead_quad_dur"
        "_w_lead_abs recipe on the fresh premium gate."
    ),
    compute=compute,
)
