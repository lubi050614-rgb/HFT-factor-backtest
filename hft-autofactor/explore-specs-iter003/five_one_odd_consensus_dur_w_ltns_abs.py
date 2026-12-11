"""Explore-lane prototype spec (iter-003 R17, family R17A).

five_one_odd_consensus_dur_w_ltns_abs: belief weighting of the admitted
five-layer one-odd consensus duration carrier by |z_300(large_trade_net_
share_60s)| -- R16B lensed this carrier only via fifth-vote-swap, never
via magnitude weighting.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND one-odd share
LAG = 5   # 5 x 3s rows = 15s velocity lookback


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
    """sign(4-layer consensus) x one-odd share x |z_300(ltns)|."""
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
    return part.select((share * consensus * zl.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_w_ltns_abs",
    mechanism=(
        "Block-flow magnitude weighting of the five-layer odd-consensus "
        "carrier: the admitted five_one_odd_consensus_dur (trailing-300s "
        "share of rows where EXACTLY ONE of five layer signs -- resting "
        "oir, live ofi_15s, touch-conc z-velocity, iopv_velocity z, wdi "
        "z -- dissents, signed by the four-layer consensus) multiplied by "
        "|z_300(large_trade_net_share_60s)|. R16B lensed this carrier "
        "ONLY by fifth-vote-swap (ltns as a SIGNED VOTE inside the "
        "configuration died there, eaten by the tradeimb lens -- signed "
        "net block flow approximates taker imbalance); the magnitude-"
        "WEIGHTING form that made ltns the R16 champion (t +34.55, "
        "patricide of agree_max at rho 0.9979 on the xwin-persist "
        "carrier) has never run on the odd-consensus carrier. The two "
        "forms ask different questions: vote-swap changes WHICH "
        "configuration counts as one-odd, the weight keeps the five-book-"
        "layer configuration and re-scales its rows by how hard block "
        "flow leans -- the conviction-magnitude recipe proven to add "
        "information. Gate: train 55d / OOS 10d + 1d embargo, purged "
        "day-blocked walk-forward; per horizon IS+OOS NW |t| >= 2.0, "
        "retention >= 0.5 same sign, |mean IC| >= 0.03 IS and OOS; panel "
        "|Spearman| <= 0.85; pooled dedup |Spearman| <= 0.85. Predicted "
        "POSITIVE RankIC at 15-300s; dedup vs the base carrier, the "
        "agree_max/consensus_mean weighted members and the xwin-persist "
        "ltns champion is the primary death channel. Warm-up null, exact "
        "zero outside one-odd rows."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, large_trade_net_share_60s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R17A brief direction 5: five_one_odd_consensus_dur got "
        "only fifth-vote-swap lenses in R16B; port the champion "
        "magnitude-weighting form."
    ),
    compute=compute,
)
