"""Explore-lane prototype spec (iter-003 round 14, family R14D).

fbi_lead_premiumvel_quad_agree_meanrun_300s: meanrun regime PORT -- the MEAN
length of four-layer episodes in which the 15s deep-reserve lead sign is
shared simultaneously by z_300(oir), z_300(ofi_15s) AND z_300(iopv_velocity)
(the premiumvel quad agreement rows), signed by the lead. Episode quality of
the creation-side confirmed lead gate.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND mean run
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
    """sign(lead) x mean quad-agreement episode length (rows) in window."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    g = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zpv.sign())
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
    name="fbi_lead_premiumvel_quad_agree_meanrun_300s",
    mechanism=(
        "Episode quality on the creation-side confirmed lead: the MEAN "
        "length of episodes inside the trailing 300s where the "
        "deep-reserve lead15 sign is shared simultaneously by the oir "
        "regime, the ofi_15s flow AND the premium velocity "
        "z_300(iopv_velocity) -- the agreement rows of the admitted "
        "premiumvel quad -- as agree-row count divided by episode-start "
        "count, signed by the lead. The pulse form fires on isolated "
        "coherent rows; a quad agreement made of LONG episodes means "
        "reserve propagation and the arbitrage-side drift have stayed "
        "jointly confirmed for minutes, i.e. demand-driven ETF "
        "displacement that AP creation keeps accommodating only slowly. "
        "Mean run length is the live run-length substrate (admitted on "
        "oir/fbi coherence, maxrun dead at rho 0.86); this port tests "
        "whether episode quality upgrades the premiumvel quad gate the "
        "same way, on a layer set that includes the external "
        "arbitrage axis rather than the touch display. Predicted "
        "positive RankIC at 15-300s; warm-up null, never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_velocity"
    ),
    inspiration=(
        "iter-003 R14D brief direction (a): meanrun regime port -- "
        "replicate the admitted oir_fbi_zvel_agree_meanrun_300s "
        "episode-quality construction on the premiumvel quad agreement "
        "rows (z_300(iopv_velocity) sharing the quad sign)."
    ),
    compute=compute,
)
