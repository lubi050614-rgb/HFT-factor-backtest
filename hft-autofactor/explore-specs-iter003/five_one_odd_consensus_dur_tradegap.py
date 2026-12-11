"""Explore-lane prototype spec (iter-003 R16, family R16B).

five_one_odd_consensus_dur_tradegap: alternate fifth lens -- z_300 of
trade_gap_ms (trade-timing void regime) replaces z_300(iopv_velocity) in
the admitted five-layer one-odd configuration.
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
    """sign(4-layer consensus) x one-odd share, trade-gap as fifth lens."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zl = _z(pl.col("trade_gap_ms"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sl, sw = zo.sign(), zf.sign(), vc.sign(), zl.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sl) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sl) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sl) & (so == sw) & (st != so))
    gap_odd = ((so == sf) & (so == st) & (so == sw) & (sl != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sl) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | gap_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(gap_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * consensus).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_tradegap",
    mechanism=(
        "Alternative fifth lens -- trade-timing void regime: the exact "
        "one-of-five-dissent configuration of the admitted "
        "five_one_odd_consensus_dur with z_300(trade_gap_ms) replacing "
        "z_300(iopv_velocity). trade_gap measures ms since the LAST "
        "print: it is the ABSENCE of trading rather than a property of "
        "trades -- a timing/attention regime lens none of the R15B trio "
        "(taker imbalance, trade size, volatility) covered. High-z rows "
        "are tape-quiet states relative to the trailing-300s norm, "
        "low-z rows are print flurries; the z-sign carries no price "
        "direction of its own. A trade-timing state out of step with "
        "four agreeing directional lenses isolates the silence-vs-frenzy "
        "rotation: book consensus building while the tape goes quiet is "
        "resting interest not yet expressed in prints. R15B proved the "
        "fifth-slot universe is far from saturated (three new lenses, "
        "zero screen deaths). Predicted POSITIVE RankIC at 15-300s if "
        "the timing axis adds; dedup vs the parent is the primary death "
        "channel. Warm-up null, exact zero outside one-odd rows."
    ),
    info_set="oir, ofi_15s, trade_gap_ms, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16B brief direction 1: NEW fifth-layer lens columns -- "
        "z_300(trade_gap_ms) (trade-timing void regime) as the "
        "dissenting/agreeing fifth layer."
    ),
    compute=compute,
)
