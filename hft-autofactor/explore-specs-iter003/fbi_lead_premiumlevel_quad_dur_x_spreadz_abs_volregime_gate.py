"""Explore-lane prototype spec (iter-003 round 18, family R18A).

fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_volregime_gate: volregime acting
on the spreadz-crossed premiumlevel member as a GATE (emit only while
|z_300(rv_300s)| >= 1.0), the purer interaction form R17 proved alive. The
brief's second slot named a "_w_volregime_abs" weight on the spreadz member,
but that product COMMUTES with slot 1's volregime-member x spreadz product
(rho 1.0 clone, banned by the R10 hard rule) -- the gate is the genuinely
distinct "weight not cross" realization of the same economic question.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window AND gate-state share
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD = 5    # 5 x 3s rows = 15s lead/lag
VGATE = 1.0  # |z_300(rv_300s)| regime threshold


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
    """sign(lead) x |lead| x quad-agree share x |spread z| x 1[|rv z|>=1]."""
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
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    zv = _z(pl.col("rv_300s"), W)
    volregime_now = (zv.abs() >= VGATE).fill_null(False).cast(pl.Float64)
    return part.select(
        (share * lead15.sign() * lead15.abs() * zsp.abs() * volregime_now)
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_volregime_gate",
    mechanism=(
        "Volregime as GATE on the spreadz-crossed premiumlevel member: "
        "the admitted fbi_lead_premiumlevel_quad_dur_x_spreadz_abs "
        "(ret 1.84 -- trailing-300s share of rows where the 15s deep-"
        "lead gap sign is shared by oir, ofi_15s and z_300(iopv_"
        "premium), signed by the lead, |lead|-weighted, crossed with "
        "|z_300(quoted_spread_ticks)|) emitted ONLY while "
        "|z_300(rv_300s)| >= 1.0 right now; rows outside the non-"
        "routine-volatility regime are exactly zero. The R18A brief's "
        "slot 2 named a _w_volregime_abs weight on the spreadz member, "
        "but that product commutes with slot 1's volregime-member x "
        "spreadz double-condition (rho 1.0 clone, the R10 hard-rule "
        "trap); the gate is the genuinely distinct realization of "
        "volregime acting as a conditioner rather than a second "
        "magnitude cross, and R17 proved lens-as-gate (multiplicative "
        "zeroing) the purer, live interaction form. The split the gate "
        "makes: a minutes-long backed-extension coherence persisting "
        "under an unusual quoting-cost state WHILE volatility itself "
        "is stretched or compressed far from norm is non-routine "
        "commitment double-confirmed -- the exhaustion reversion "
        "against the lead sign concentrates in the vol-regime rows; "
        "the same spread-conditioned coherence in vol-neutral windows "
        "is ordinary and zeroed out. Gate (runner-baked): split = "
        "\"train 55d / OOS 10d + 1d embargo, purged day-blocked walk-"
        "forward\"; criteria = \"RankIC-primary: per horizon IS+OOS "
        "Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean "
        "IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85.\" Predicted NEGATIVE RankIC "
        "at 15-900s; gate sparsity under the IC floor and dedup rho "
        "against the spread-z and volregime single members are the "
        "death channels. Warm-up null, exact zero outside vol-regime "
        "rows."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "rv_300s, quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R18A brief direction 2: volregime on the spreadz-"
        "crossed premiumlevel carrier as conditioner not cross; the "
        "named product would commute with slot 1 (R10 trap), so the "
        "gate form carries the slot's economic question."
    ),
    compute=compute,
)
