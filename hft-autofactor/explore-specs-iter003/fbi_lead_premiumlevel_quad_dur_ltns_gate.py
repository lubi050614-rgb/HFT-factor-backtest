"""Explore-lane prototype spec (iter-003 R18, family R18C).

fbi_lead_premiumlevel_quad_dur_ltns_gate: the negative-sign premiumlevel
duration lineage (admitted as fbi_lead_premiumlevel_quad_dur_w_lead_abs,
three generations) gated by the CURRENT block-flow footprint intensity --
emitted only while |z_300(large_trade_net_share_60s)| >= 1.0. Gating is
untested on this lineage; the zero-mass may differentiate from the dense
w_ltshare library member.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window AND gate-state share
VEL = 5      # 5 x 3s rows = 15s velocity lookback
LEAD = 5     # 5 x 3s rows = 15s lead/lag
LGATE = 1.0  # two-sided |z_300(large_trade_net_share_60s)| regime threshold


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
    """premiumlevel quad-agree share x lead terms x 1[|ltns z| >= 1.0 now]."""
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
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    blocks_now = (zl.abs() >= LGATE).cast(pl.Float64)
    return part.select(
        (share * lead15.sign() * lead15.abs() * blocks_now).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_premiumlevel_quad_dur_ltns_gate",
    mechanism=(
        "Backed-extension exhaustion gated on the block-flow arena: the "
        "negative-sign lineage base admitted as "
        "fbi_lead_premiumlevel_quad_dur_w_lead_abs (R14, three "
        "generations -- trailing-300s share of rows where the 15s "
        "deep-lead gap sign is shared by oir, ofi_15s and z_300("
        "iopv_premium), signed by the lead and |lead|-weighted, the slow "
        "level leg burning as a sustained backed-extension regime) "
        "emitted ONLY while |z_300(large_trade_net_share_60s)| >= 1.0 "
        "right now; rows outside the stretched-block-flow regime are "
        "exactly zero. The lineage has only ever been WEIGHTED or "
        "CROSSED (w_ltshare, x_spreadz, x_volregime, triple-condition "
        "members); lens-as-GATE is untested here, and the zero-mass "
        "outside regime rows is the structural feature that may "
        "differentiate it from the dense w_ltshare library member -- a "
        "weight multiplies everywhere, a gate removes. Sustained "
        "four-layer backed extension that burns while big directional "
        "prints are active is the most expensive regime to hold the "
        "stretched gap: institutional flow pays the AP "
        "creation/redemption cost, sharpening the exhaustion reversion "
        "AGAINST the lead; the same extension on a block-quiet tape may "
        "simply drift. The two-sided magnitude keeps the gate "
        "direction-free (direction belongs to the lead sign). Gate: "
        "train 55d / OOS 10d + 1d embargo, purged day-blocked "
        "walk-forward. RankIC-primary: per horizon IS+OOS Newey-West "
        "|t|>=2.0, retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS "
        "mean IC|>=0.03; panel |Spearman|<=0.85; pooled dedup "
        "|Spearman|<=0.85. Predicted NEGATIVE RankIC at 15-900s under "
        "the exhaustion-against-lead convention; gate sparsity under the "
        "floor and dedup vs the w_ltshare/x_spreadz lineage members are "
        "the death channels. Warm-up null, exact zero outside "
        "block-regime rows."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R18C brief direction 6-7: lens-gate form expansion -- "
        "ltns regime gate on the fbi_lead premiumlevel dur lineage, never "
        "gated in three generations."
    ),
    compute=compute,
)
