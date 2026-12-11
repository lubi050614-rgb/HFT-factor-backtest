"""Explore-lane prototype spec (iter-003 R14, family R14C).

five_one_consensus_xwin_persist_dur: cross-window persistence of the
five-layer supermajority -- trailing share of rows where the exact
one-of-five-dissent configuration (slow 300s z-view) AND a >=4-of-5
supermajority (fast 60s z-view) point the SAME direction, signed by the
common direction. The quad_consensus_xwin_persist_dur recipe on the richer
five-layer carrier.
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
    """common direction x share of rows supermajority persists across views."""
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
    return part.select((share * common).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_consensus_xwin_persist_dur",
    mechanism=(
        "Cross-window persistent five-layer supermajority: the "
        "trailing-300s share of rows where the exact one-of-five dissent "
        "configuration with a four-layer consensus direction (slow 300s "
        "z-view over resting oir, live ofi_15s, executable touch-conc "
        "z-velocity, iopv_velocity z and deep wdi z) coincides with a "
        "four-or-five-of-5 supermajority under the fast 60s z-view "
        "pointing the SAME way, signed by the common direction. Ports the "
        "admitted quad_consensus_xwin_persist_dur recipe (+0.1803, t 21.7 "
        "-- cross-window persistence lives ONLY at the consensus layer) "
        "onto the richer five-layer carrier. A supermajority direction "
        "that is invariant across the 60s and 300s time scales is durable "
        "commitment -- slow re-quoting and fast flow both leaning one way "
        "-- while a direction that flips between scales is churn. "
        "Predicted POSITIVE RankIC at 15-900s; warm-up null."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14C brief direction (b): five_one cross-window -- the "
        "supermajority persisting across two trailing windows (60s fast "
        "z-view vs 300s slow z-view), the quad xwin recipe on the richer "
        "carrier."
    ),
    compute=compute,
)
