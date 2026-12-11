"""Explore-lane prototype spec (iter-003 R17, family R17D).

five_one_odd_consensus_dur_ltns_gate: the admitted five-layer one-odd
consensus duration gated by the CURRENT block-flow extremity regime --
emitted only while |z_300(large_trade_net_share_60s)| >= 1.0. Two-sided
extremeness gate (signed lens), NEW carrier x NEW lens pair.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND one-odd share
LAG = 5     # 5 x 3s rows = 15s velocity lookback
GATE = 1.0  # two-sided |z_300(large_trade_net_share_60s)| regime threshold


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(4-layer consensus) x one-odd share x 1[|block-flow z| >= 1.0]."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sp, sw = zo.sign(), zf.sign(), vc.sign(), zp.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sp) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sp) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sp) & (so == sw) & (st != so))
    iop_odd = ((so == sf) & (so == st) & (so == sw) & (sp != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sp) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | iop_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    block_now = (zl.abs() >= GATE).cast(pl.Float64)
    return part.select((share * consensus * block_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_ltns_gate",
    mechanism=(
        "Supermajority concession read under a stretched block-flow "
        "footprint: the five_one_odd_consensus_dur lineage (trailing-"
        "300s share of rows where EXACTLY ONE of five layer signs "
        "dissents, signed by the four-layer consensus) emitted ONLY "
        "while |z_300(large_trade_net_share_60s)| >= 1.0 right now; "
        "rows outside the block-flow extremity regime are exactly zero. "
        "Form (b) lens-as-gate, NEW carrier x NEW lens pair. large_"
        "trade_net_share is SIGNED, so the gate is the two-sided "
        "EXTREMENESS of the institutional net-flow footprint -- block "
        "activity stretched in EITHER direction, a pure regime filter "
        "that does not impose its own direction on the consensus-signed "
        "output. A 4-vs-1 consensus resolving its lone dissenter while "
        "institutional prints are stretched is supermajority working "
        "through an active block regime: either block flow is consuming "
        "the dissent (resolution paid for) or block flow IS the "
        "dissenter's footprint being absorbed -- both readings sharpen "
        "the continuation read versus block-neutral windows. The 1.0 "
        "sigma two-sided threshold keeps the joint state above the "
        "|mean IC| >= 0.03 floor on the already-sparse one-odd carrier. "
        "Predicted POSITIVE RankIC at 15-300s in the consensus "
        "direction; gate sparsity under the floor is the primary death "
        "channel. Warm-up null, exact zero outside extremity-regime "
        "rows."
    ),
    info_set=(
        "oir, ofi_15s, iopv_velocity, wdi, large_trade_net_share_60s, "
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R17D brief direction 4: lens gate expansion -- ltns "
        "extremeness gate on the five_one_odd carrier (R16B gate recipe "
        "on a NEW carrier x NEW lens pair)."
    ),
    compute=compute,
)
