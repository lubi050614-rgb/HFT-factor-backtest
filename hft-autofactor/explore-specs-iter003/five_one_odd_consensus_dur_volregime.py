"""Explore-lane prototype spec (iter-003 R15, family R15B).

five_one_odd_consensus_dur_volregime: alternate fifth lens -- z_300 of
rv_300s (volatility-regime layer) replaces z_300(iopv_velocity) in the
admitted five-layer one-odd configuration.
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
    """sign(4-layer consensus) x one-odd share, volatility as fifth lens."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zv = _z(pl.col("rv_300s"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sv, sw = zo.sign(), zf.sign(), vc.sign(), zv.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sv) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sv) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sv) & (so == sw) & (st != so))
    vol_odd = ((so == sf) & (so == st) & (so == sw) & (sv != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sv) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | vol_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(vol_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * consensus).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_volregime",
    mechanism=(
        "Alternative fifth lens -- volatility regime: the exact "
        "one-of-five-dissent configuration of the admitted "
        "five_one_odd_consensus_dur with z_300(rv_300s) replacing "
        "z_300(iopv_velocity). rv_300s is a pure REGIME lens: realized "
        "variance carries no directional sign of its own, only a "
        "stretched-vs-compressed state relative to its own trailing "
        "norm, so this is the sharpest test of whether the five_one "
        "aggregate needs a directional fifth vote at all. RV is "
        "expected ORTHOGONAL to the book/flow/iopv lenses by "
        "construction (it measures magnitude of moves, not their sign "
        "or queue placement), so this variant maximizes construction "
        "distance from the parent and from bookslope/premiumlevel "
        "(both local-book). If the supermajority signal survives "
        "replacing the arbitrage axis with a volatility state, the "
        "carrier's information is genuinely in the 4-vs-1 structure; "
        "if it collapses, the fifth lens must be directional. "
        "Predicted POSITIVE RankIC at 15-300s if structure survives; "
        "dedup is a weaker death channel here than for local-book "
        "substitutes (orthogonality expected). Warm-up null, exact "
        "zero outside one-odd rows."
    ),
    info_set="oir, ofi_15s, rv_300s, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R15B brief direction (c): alternative-fifth-layer "
        "universe -- z_300(rv_300s) (volatility regime, expected "
        "orthogonal) as the dissenting/agreeing fifth layer."
    ),
    compute=compute,
)
