"""Explore-lane prototype spec (iter-003 round 18, family R18A).

five_one_odd_consensus_dur_premiumlevel_w_volregime_abs: VOLATILITY-REGIME
magnitude weighting of the premiumlevel-lens five-layer one-odd consensus
carrier -- does the R17 king axis beat the agree_max belief weight (+0.1709)
here too, as it beat ltns on the xwin-persist carrier?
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
    """sign(consensus) x one-odd share x |z_300(rv_300s)|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zg = _z(pl.col("iopv_premium"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sg, sw = zo.sign(), zf.sign(), vc.sign(), zg.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sg) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sg) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sg) & (so == sw) & (st != so))
    gap_odd = ((so == sf) & (so == st) & (so == sw) & (sg != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sg) & (sw != so))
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
    zv = _z(pl.col("rv_300s"), W)
    return part.select((share * consensus * zv.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_premiumlevel_w_volregime_abs",
    mechanism=(
        "King axis onto the premiumlevel fifth-vote carrier: the "
        "admitted five_one_odd_consensus_dur_premiumlevel (R14 "
        "admission +0.1639, t 25.0 -- trailing-300s share of exact "
        "one-of-five dissent rows with z_300(iopv_premium) as the "
        "fifth lens, signed by the 4-layer consensus) weighted by "
        "|z_300(rv_300s)|. The carrier's only weighted member so far "
        "is the agree_max belief weight (+0.1709, R16D); the R17 "
        "weighting-hierarchy law crowned volregime > ltns > agree_max "
        "> consensus_mean on the xwin-persist consensus carrier, and "
        "the open question is whether the magnitude axis beats the "
        "belief weight on the premiumlevel dissent carrier too. "
        "Realized variance is a pure-magnitude coordinate near-"
        "orthogonal to the book/flow/gap construction of the one-odd "
        "share: a 4-vs-1 supermajority whose concession episodes "
        "persist through stretched volatility is durable commitment "
        "surviving turbulence, and one persisting through compressed "
        "vol is quiet accumulation; either non-routine vol state "
        "should concentrate the consensus continuation while vol-"
        "neutral windows carry near-zero weight. Gate (runner-baked): "
        "split = \"train 55d / OOS 10d + 1d embargo, purged day-"
        "blocked walk-forward\"; criteria = \"RankIC-primary: per "
        "horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 same "
        "sign, |IS mean IC|>=0.03 and |OOS mean IC|>=0.03; panel "
        "|Spearman|<=0.85; pooled dedup |Spearman|<=0.85.\" Predicted "
        "POSITIVE RankIC at 15-300s; dedup rho against the unweighted "
        "lens parent and the agree_max member is the primary death "
        "channel. Warm-up null, exact zero outside one-odd rows."
    ),
    info_set=(
        "oir, ofi_15s, wdi, iopv_premium, rv_300s, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R18A brief direction 5: volregime weighting of the "
        "premiumlevel-lens fifth-vote carrier -- does the magnitude "
        "axis beat agree_max here too?"
    ),
    compute=compute,
)
