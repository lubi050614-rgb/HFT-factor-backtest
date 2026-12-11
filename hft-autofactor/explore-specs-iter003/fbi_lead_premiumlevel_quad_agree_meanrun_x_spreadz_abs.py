"""Explore-lane prototype spec (iter-003 R15, family R15A).

fbi_lead_premiumlevel_quad_agree_meanrun_x_spreadz_abs: SPREAD-Z x DURATION
composite -- the admitted premiumlevel episode-quality (mean run length)
carrier further weighted by |z_300(quoted_spread_ticks)|.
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
    """sign(lead) x mean premiumlevel quad-agree episode length x |spread z|."""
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
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (mean_run * lead15.sign() * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_agree_meanrun_x_spreadz_abs",
    mechanism=(
        "Spread-z x episode-quality composite on the premiumlevel gate: "
        "the admitted mean-run carrier (MEAN length of consecutive "
        "agreement episodes of the premiumlevel quad gate -- lead sign "
        "shared by oir, ofi_15s and z_300(iopv_premium) -- inside the "
        "trailing 300s, signed by the lead) multiplied by "
        "|z_300(quoted_spread_ticks)|. Episode quality and liquidity-"
        "state rarity composed: long unbroken backed-extension spells "
        "are the natural signature of genuinely queued AP "
        "creation/redemption on the slow level gate, and such spells "
        "running under an UNUSUAL spread backdrop (stressed wide or "
        "urgent tight quoting) are the rarest, most committed "
        "configuration -- where the negative-sign dur lineage's "
        "late-stage reversion against the lead sign should bite "
        "hardest. Windows without an episode start stay null, "
        "constant-spread windows weight neutral zero. Predicted "
        "NEGATIVE RankIC at 15-900s like the parent carrier; warm-up "
        "null, never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R15A brief direction (a): spread-z x duration "
        "composites -- weight the premiumlevel_quad_agree_meanrun base "
        "by |z_300(quoted_spread_ticks)|."
    ),
    compute=compute,
)
