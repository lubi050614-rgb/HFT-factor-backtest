"""Explore-lane prototype spec (iter-003 R13, family R13C).

five_one_odd_consensus_dur: five-layer sign configuration -- trailing share
of rows where EXACTLY ONE of {oir, ofi_15s, touchconc z-velocity,
iopv_velocity z, wdi z} dissents from the other four, signed by the
four-layer consensus direction.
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
    """sign(4-layer consensus) x share of exactly-one-of-five-dissent rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sp, sw = zo.sign(), zf.sign(), vc.sign(), zp.sign(), zw.sign()
    # which single layer (if any) is the lone dissenter among the five
    oir_odd = ((sf == st) & (sf == sp) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sp) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sp) & (so == sw) & (st != so))
    iop_odd = ((so == sf) & (so == st) & (so == sw) & (sp != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sp) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | iop_odd | wdi_odd).cast(pl.Float64)
    # consensus = the sign shared by the four agreeing layers
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * consensus).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur",
    mechanism=(
        "Five-layer supermajority consensus: the trailing-300s share of rows "
        "where EXACTLY ONE of FIVE layer signs -- resting oir, live "
        "ofi_15s, executable touch-concentration z-velocity, iopv_velocity "
        "z and the 5-level depth imbalance wdi z -- dissents from the other "
        "four, signed by the four-layer consensus direction. Round 12's "
        "champion used four layers; this extends the clean-single-dissent "
        "aggregate to the full available layer set, spanning resting, live, "
        "executable, cross-market-arbitrage and DEEP-book views at once. A "
        "4-vs-1 supermajority across every independent lens the panel offers "
        "is the market's most committed unambiguous state, and the lone "
        "dissenter is the queue with nowhere left to hide, so continuation "
        "follows the consensus: POSITIVE RankIC. The rarer state is "
        "expected to be sparser but cleaner than the four-layer parent. "
        "Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13C direction (d): five-layer odd state -- extend the "
        "round-12 one-odd-man consensus aggregate to both premium and wdi "
        "added as fourth and fifth layers."
    ),
    compute=compute,
)
