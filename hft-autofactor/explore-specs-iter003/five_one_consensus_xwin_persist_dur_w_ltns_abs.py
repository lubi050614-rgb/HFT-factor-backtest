"""Explore-lane prototype spec (iter-003 R16, family R16B).

five_one_consensus_xwin_persist_dur_w_ltns_abs: the admitted cross-window
persistence five_one carrier weighted by |z_300(large_trade_net_share_60s)|
-- durable commitment under an extreme block-flow footprint regime.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for slow z AND persist share
W_F = 20   # 20 x 3s rows = 60s trailing window for the fast z-view
LAG = 5    # 5 x 3s rows = 15s velocity lookback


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
    """common direction x persist share x |z_300(block-flow net share)|."""
    ta = _touch_conc_asym()
    # slow 300s view: exact one-of-five dissent (five_one configuration)
    zo, zf = _z(pl.col("oir"), W), _z(pl.col("ofi_15s"), W)
    zc = _z(ta, W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sp, sw = zo.sign(), zf.sign(), vc.sign(), zp.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sp) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sp) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sp) & (so == sw) & (st != so))
    iop_odd = ((so == sf) & (so == st) & (so == sw) & (sp != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sp) & (sw != so))
    consensus_s = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    # fast 60s view: >=4-of-5 supermajority (4-vs-1 or unanimous, decisive)
    zo_f, zf_f = _z(pl.col("oir"), W_F), _z(pl.col("ofi_15s"), W_F)
    zc_f = _z(ta, W_F)
    vc_f = zc_f - zc_f.shift(LAG)
    zp_f = _z(pl.col("iopv_velocity"), W_F)
    zw_f = _z(pl.col("wdi"), W_F)
    ssum_f = zo_f.sign() + zf_f.sign() + vc_f.sign() + zp_f.sign() + zw_f.sign()
    allnz_f = (
        zo_f.sign().abs() + zf_f.sign().abs() + vc_f.sign().abs()
        + zp_f.sign().abs() + zw_f.sign().abs()
    ) == 5.0
    maj_f = (
        pl.when(allnz_f & (ssum_f.abs() >= 3.0))
        .then(ssum_f.sign())
        .otherwise(pl.lit(0.0))
    )
    persist = (
        (consensus_s != 0.0) & (maj_f != 0.0) & (consensus_s == maj_f)
    ).cast(pl.Float64)
    common = pl.when(persist == 1.0).then(consensus_s).otherwise(pl.lit(0.0))
    share = persist.rolling_mean(window_size=W, min_samples=W)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select((share * common * zl.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_consensus_xwin_persist_dur_w_ltns_abs",
    mechanism=(
        "Durable commitment under an extreme block-flow footprint: the "
        "admitted five_one_consensus_xwin_persist_dur (+0.1383, t 31.4 -- "
        "cross-window persistent five-layer supermajority duration) "
        "weighted by |z_300(large_trade_net_share_60s)|, a NEW "
        "trade-behavior lens axis. The belief-weighting lineage won by "
        "patricide in R15B (agree_max_abs killed its unweighted parent "
        "at rho 0.9989): the carrier's rows gain information when "
        "multiplied by an independent conviction magnitude. "
        "large_trade_net_share is the signed share of the largest ~10% "
        "of prints; its MAGNITUDE (this weight, direction-free) marks "
        "how strongly block-size flow is currently leaning either way -- "
        "the institutional-footprint intensity. A cross-scale-invariant "
        "supermajority persisting while block flow is stretched far out "
        "on its own tail is durable commitment WITH big players actively "
        "positioned, from both the time-scale and trade-behavior sides. "
        "Predicted POSITIVE RankIC at 15-300s; dedup vs the parent and "
        "the agree_max/spreadz weighted siblings is the primary death "
        "channel. Warm-up null, exact zero outside persist rows."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, large_trade_net_share_60s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16B brief direction 2(a)/3: belief weighting of the "
        "proven xwin-persist carrier by |z| of a NEW trade-behavior "
        "lens column (large_trade_net_share_60s)."
    ),
    compute=compute,
)
