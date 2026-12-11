"""Explore-lane prototype spec (iter-003 round 18, family R18A).

five_one_consensus_xwin_persist_dur_x_volregime_abs_w_ltns_abs: compose the
king's volregime cross with the block-flow magnitude weight on the king
carrier -- the two axes the R16/R17 weighting-hierarchy battles were fought
over, jointly, on the champion consensus carrier.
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
    """common direction x persist share x |rv z| x |ltns z|."""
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
    zv = _z(pl.col("rv_300s"), W)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select(
        (share * common * zv.abs() * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="five_one_consensus_xwin_persist_dur_x_volregime_abs_w_ltns_abs",
    mechanism=(
        "Compose the king axis with the dethroned champion lens on the "
        "king carrier: five_one_consensus_xwin_persist_dur_x_"
        "volregime_abs (R17 project-wide champion, +0.1412@15s, t "
        "+36.25 -- trailing-300s share of rows where the slow exact "
        "one-of-five dissent configuration and the fast >=4-of-5 "
        "supermajority point the SAME direction, signed by the common "
        "direction, weighted by |z_300(rv_300s)|) additionally "
        "weighted by |z_300(large_trade_net_share_60s)|. The R16 ltns "
        "weight was the king's predecessor (t +34.55 on this carrier, "
        "patricided by volregime at rho 0.9920); composing the two "
        "asks whether the block-flow MAGNITUDE (direction-free here) "
        "carries residual increment INSIDE the volregime-weighted "
        "form. The coordinates are construction-distant: realized-"
        "variance regime stretch vs signed-block-flow lean magnitude. "
        "A cross-scale-invariant supermajority persisting through a "
        "non-routine vol state while block-size prints lean hard is "
        "durable commitment with institutional skin in the game. Gate "
        "(runner-baked): split = \"train 55d / OOS 10d + 1d embargo, "
        "purged day-blocked walk-forward\"; criteria = \"RankIC-"
        "primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup "
        "|Spearman|<=0.85.\" Predicted POSITIVE RankIC at 15-900s; "
        "triple-product sparsity under the IC floor and dedup rho "
        "against the king parent and the ltns-weighted predecessor "
        "are the death channels. Warm-up null, exact zero outside "
        "persist rows."
    ),
    info_set=(
        "oir, ofi_15s, iopv_velocity, wdi, rv_300s, "
        "large_trade_net_share_60s, bid1_qty, ask1_qty, depth_bid5, "
        "depth_ask5"
    ),
    inspiration=(
        "iter-003 R18A brief direction 12: volregime cross + ltns "
        "weight composition on the king carrier -- the two live "
        "weighting generations composed."
    ),
    compute=compute,
)
