"""Explore-lane prototype spec (iter-003 R17, family R17A).

fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_w_ltshare_abs_x_ltns_abs:
THIRD CONDITION on the ret-1.79 spread-z x participation-lens composite --
|z_300(large_trade_net_share_60s)| added to the R16B-admitted ltshare
member of the premiumlevel_dur lineage.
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
    """premiumlevel quad-agree share x lead terms x |spread z| x both lenses."""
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
    zl = _z(pl.col("large_trade_share_60s"), W)
    zn = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select(
        (share * lead15.sign() * lead15.abs() * zsp.abs() * zl.abs() * zn.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_w_ltshare_abs_x_ltns_abs",
    mechanism=(
        "Third condition on the ret-1.79 composite: the R16B-admitted "
        "fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_w_ltshare_abs (ret "
        "1.79, -0.0558@60s t -14.97, true replacement of the first-lens "
        "parent at rho 0.9979 -- trailing-300s share of rows where the "
        "15s deep-lead gap sign is shared by oir, ofi_15s and z_300("
        "iopv_premium), signed by the lead, |lead|-weighted, further "
        "weighted by |z_300(quoted_spread_ticks)| and |z_300("
        "large_trade_share_60s)|, predicted NEGATIVE IC) additionally "
        "multiplied by |z_300(large_trade_net_share_60s)|. The R16 lens "
        "law says the signed-net-flow MAGNITUDE and the unsigned "
        "participation share each carry increment -- here the third "
        "condition separates, within the stretched-participation state, "
        "the rows where block flow is ALSO leaning hard from the rows "
        "where large prints dominate volume without a net lean: the "
        "exhaustion reversion AGAINST the lead should sharpen most when "
        "big prints are both numerous in share and directionally "
        "stretched, because that is when the backed extension is most "
        "expensive to hold. The premiumlevel_dur lineage has produced "
        "three consecutive replacement generations -- the liveest "
        "negative-sign lineage in the library. Gate: train 55d / OOS 10d "
        "+ 1d embargo, purged day-blocked walk-forward; per horizon "
        "IS+OOS NW |t| >= 2.0, retention >= 0.5 same sign, |mean IC| >= "
        "0.03 IS and OOS; panel |Spearman| <= 0.85; pooled dedup "
        "|Spearman| <= 0.85. Predicted NEGATIVE RankIC at 15-900s; "
        "quad-product sparsity under the IC floor and dedup vs the "
        "ltshare parent member are the primary death channels. Warm-up "
        "null, never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "quoted_spread_ticks, large_trade_share_60s, large_trade_net_share_60s"
    ),
    inspiration=(
        "iter-003 R17A brief direction 3: the ret-1.79 premiumlevel_dur "
        "x spreadz lineage invites the other R16 lens as third "
        "condition -- ltns magnitude on top of the admitted ltshare "
        "member."
    ),
    compute=compute,
)
