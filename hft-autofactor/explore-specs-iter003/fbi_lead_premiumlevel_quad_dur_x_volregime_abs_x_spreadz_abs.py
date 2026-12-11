"""Explore-lane prototype spec (iter-003 round 18, family R18A).

fbi_lead_premiumlevel_quad_dur_x_volregime_abs_x_spreadz_abs: DOUBLE-CONDITION
next generation of the premiumlevel negative-sign lineage -- the admitted
volregime member (t -31.56) additionally crossed with |z_300(quoted_spread_ticks)|,
composing the two live weighting laws on the richest negative-sign carrier.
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
    """sign(lead) x |lead| x quad-agree share x |rv z| x |spread z|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)
    vo = zo - zo.shift(VEL)                    # top-of-book z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zp.sign())
    ).fill_null(False).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    zv = _z(pl.col("rv_300s"), W)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (share * lead15.sign() * lead15.abs() * zv.abs() * zsp.abs())
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_dur_x_volregime_abs_x_spreadz_abs",
    mechanism=(
        "Double-condition next generation of the premiumlevel negative-"
        "sign lineage: the admitted fbi_lead_premiumlevel_quad_dur_x_"
        "volregime_abs (t -31.56 -- trailing-300s share of rows where "
        "the 15s deep-lead gap sign is shared by oir, ofi_15s and "
        "z_300(iopv_premium), signed by the lead and weighted by "
        "|lead15| and by |z_300(rv_300s)|) additionally multiplied by "
        "|z_300(quoted_spread_ticks)|. Composes the two live weighting "
        "laws on the lineage that has produced three consecutive "
        "replacement generations: volregime is the pure-magnitude axis "
        "near-orthogonal to the book/premium construction (the R17 "
        "project-wide king axis), spread-z is the ONLY interaction "
        "dimension that keeps strengthening OOS (retention > 1 "
        "enhancement; the lineage's own spread-z composite posted ret "
        "1.84 in R15). A minutes-long backed-extension coherence "
        "persisting under BOTH a non-routine volatility state and a "
        "non-routine quoting-cost state is the most expensive "
        "conviction to maintain on the tape -- the late-stage "
        "exhaustion/reversion against the lead sign should sharpen "
        "most there. Gate (runner-baked): split = \"train 55d / OOS "
        "10d + 1d embargo, purged day-blocked walk-forward\"; criteria "
        "= \"RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup "
        "|Spearman|<=0.85.\" Predicted NEGATIVE RankIC at 15-900s; "
        "double-product sparsity under the IC floor and dedup rho "
        "against the single-lens parents (volregime member, spread-z "
        "member, ltshare/ltns members) are the primary death "
        "channels. Warm-up null, never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "rv_300s, quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R18A brief direction 1: premiumlevel quad dur next "
        "generation -- spreadz double-condition (ret-enhancement axis) "
        "on the admitted volregime member of the richest negative-sign "
        "lineage."
    ),
    compute=compute,
)
