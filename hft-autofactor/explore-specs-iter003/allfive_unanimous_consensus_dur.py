"""Explore-lane prototype spec (iter-003 R14, family R14C).

allfive_unanimous_consensus_dur: five-layer UNANIMITY state -- trailing
share of rows where ALL five layer signs agree and are decisive (5-vs-0),
signed by the common direction. The rarest, purest consensus cell, sibling
of the admitted 4-vs-1 five_one parent.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND unanimity share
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
    """sign(unanimous direction) x trailing share of all-five-agree rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sp, sw = zo.sign(), zf.sign(), vc.sign(), zp.sign(), zw.sign()
    allfive = (
        (so == sf) & (so == st) & (so == sp) & (so == sw) & (so != 0.0)
    ).cast(pl.Float64)
    unan = pl.when(allfive == 1.0).then(so).otherwise(pl.lit(0.0))
    share = allfive.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * unan).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="allfive_unanimous_consensus_dur",
    mechanism=(
        "Unanimity state duration: the trailing-300s share of rows where "
        "ALL five layer signs -- resting oir, live ofi_15s, executable "
        "touch-concentration z-velocity, iopv_velocity z and deep wdi z -- "
        "agree and are decisive (5-vs-0), signed by the common direction. "
        "The sibling cell of the admitted five_one_odd_consensus_dur "
        "4-vs-1 parent: unanimity across every independent lens the panel "
        "offers leaves NO opposing queue anywhere -- resting, live, "
        "executable, cross-market and deep views all tilted one way. If "
        "the information in the consensus aggregate saturates at 4-vs-1 "
        "(the lone dissenter being the informative object), this purer "
        "cell dedup-dies against the parent; if commitment breadth still "
        "adds at the margin, unanimity carries even stronger continuation. "
        "Predicted POSITIVE RankIC at 15-900s; warm-up null, exact zero "
        "outside unanimous rows."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14C brief direction (c): unanimity contrast -- the "
        "all-FIVE agree (5-vs-0) share/duration signed by the common "
        "direction, rarest and purest consensus cell vs the 4-vs-1 parent."
    ),
    compute=compute,
)
