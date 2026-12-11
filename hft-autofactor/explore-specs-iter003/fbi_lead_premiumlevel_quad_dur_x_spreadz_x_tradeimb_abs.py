"""Explore-lane prototype spec (iter-003 R16, family R16D).

fbi_lead_premiumlevel_quad_dur_x_spreadz_x_tradeimb_abs: DOUBLE-LENS
composite on the strongest premiumlevel duration base -- the admitted
negative-sign champion weighted by |z_300(quoted_spread_ticks)| AND
|z_300(trade_imbalance_60s)| simultaneously (the two strongest live
weighting axes composed on the retention-1.84 base).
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
    """sign(lead) x |lead| x quad-agree share x |spread z| x |taker z|."""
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
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    zt = _z(pl.col("trade_imbalance_60s"), W)
    return part.select(
        (share * lead15.sign() * lead15.abs() * zsp.abs() * zt.abs())
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_dur_x_spreadz_x_tradeimb_abs",
    mechanism=(
        "Double-lens composite on the strongest duration base: the "
        "admitted premiumlevel duration base (trailing-300s SHARE of "
        "rows where the 15s deep-lead gap sign is shared by oir, "
        "ofi_15s and z_300(iopv_premium), signed by the lead and "
        "weighted by |lead15|) multiplied by BOTH "
        "|z_300(quoted_spread_ticks)| AND |z_300(trade_imbalance_60s)| "
        "-- the two strongest live weighting axes at once: spread-z "
        "alone posted retention 1.84 on exactly this base (the single "
        "strongest OOS-vs-IS enhancement in R15, from a spreadz-"
        "weighted family that returned ret 1.16-1.84 across the board), "
        "and the taker-flow lens is the strongest of the three new "
        "R15B lenses. The double lens isolates the rarest joint "
        "backdrop: a minutes-long backed-extension regime holding under "
        "an UNUSUAL quoting state AND stretched aggressive flow "
        "simultaneously -- commitment confirmed from the liquidity side "
        "and the trade side at once, where the negative-sign lineage's "
        "reversion against the lead sign should bite hardest. Constant-"
        "spread or taker-neutral windows map to zero weight. Predicted "
        "NEGATIVE RankIC at 15-900s; double-product sparsity under the "
        "|mean IC| >= 0.03 floor is the primary death channel. Warm-up "
        "null, never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "quoted_spread_ticks, trade_imbalance_60s"
    ),
    inspiration=(
        "iter-003 R16D brief direction (1): premiumlevel_dur lens "
        "expansion -- double-lens form composing spread-z with the "
        "trade-imbalance lens on the retention-1.84 duration base."
    ),
    compute=compute,
)
