"""Explore-lane prototype spec (iter-003 R16, family R16D).

fbi_lead_premiumlevel_quad_dur_x_tradesize_abs: INSTITUTIONAL-FOOTPRINT lens
weighting of the strongest premiumlevel duration base -- the admitted
negative-sign champion weighted by |z_300(avg_trade_size_60s)|, the second
of the three new fifth-layer lenses proved alive in R15B.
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
    """sign(lead) x |lead| x premiumlevel quad-agree share x |trade-size z|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zp.sign())
    ).fill_null(False).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    za = _z(pl.col("avg_trade_size_60s"), W)
    return part.select(
        (share * lead15.sign() * lead15.abs() * za.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_dur_x_tradesize_abs",
    mechanism=(
        "Lens expansion of the strongest duration base, institutional-"
        "footprint axis: the admitted premiumlevel duration base "
        "(trailing-300s SHARE of rows where the 15s deep-lead gap sign "
        "is shared by oir, ofi_15s and z_300(iopv_premium), signed by "
        "the lead and weighted by |lead15|; whose spread-z composite "
        "posted retention 1.84 in R15, the round's strongest OOS-vs-IS "
        "enhancement) weighted by |z_300(avg_trade_size_60s)| -- the "
        "second of the three new fifth-layer lenses proved alive in "
        "R15B (the size lens carried its five-layer xwin carrier at "
        "+0.1662, the round's highest IC). avg_trade_size is a "
        "participation-regime axis: unusually large prints mark block/"
        "institutional activity rather than direction. A minutes-long "
        "backed-extension regime persisting while average trade size is "
        "stretched is four-layer coherence with institutional-size flow "
        "resident -- large-order commitment to the stretched gap raises "
        "the cost of holding it, so the negative-sign lineage's "
        "late-stage reversion against the lead sign should deepen; "
        "size-neutral windows carry near-zero weight. Predicted NEGATIVE "
        "RankIC at 15-900s; warm-up null, never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "avg_trade_size_60s"
    ),
    inspiration=(
        "iter-003 R16D brief direction (1): premiumlevel_dur lens "
        "expansion -- the three new R15B fifth-layer lenses applied to "
        "the retention-1.84 duration base in place of spread-z."
    ),
    compute=compute,
)
