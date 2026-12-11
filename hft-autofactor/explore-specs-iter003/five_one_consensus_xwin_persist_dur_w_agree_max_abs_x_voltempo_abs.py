"""Explore-lane prototype spec (iter-003 R16, family R16B).

five_one_consensus_xwin_persist_dur_w_agree_max_abs_x_voltempo_abs: the
R15B-admitted agree_max-weighted cross-window persist carrier further
weighted by |z_300(buy_vol_60s + sell_vol_60s)| -- conviction-structure
double composite with the NEW executed-volume tempo lens.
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


def _vol_tempo() -> pl.Expr:
    """Total side-attributed executed volume (buy + sell, raw units)."""
    return pl.col("buy_vol_60s").cast(pl.Float64) + pl.col("sell_vol_60s").cast(pl.Float64)


def compute(part: pl.DataFrame) -> pl.Series:
    """common direction x persist share x agreeing-max |z| x |vol-tempo z|."""
    ta = _touch_conc_asym()
    # slow 300s view: exact one-of-five dissent (five_one configuration)
    zo, zf = _z(pl.col("oir"), W), _z(pl.col("ofi_15s"), W)
    zc = _z(ta, W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer belief = extremeness of its migration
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
    agree_max = (
        pl.when(oir_odd).then(pl.max_horizontal(zf.abs(), zvc.abs(), zp.abs(), zw.abs()))
        .when(ofi_odd).then(pl.max_horizontal(zo.abs(), zvc.abs(), zp.abs(), zw.abs()))
        .when(tou_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zp.abs(), zw.abs()))
        .when(iop_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zw.abs()))
        .when(wdi_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zp.abs()))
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
    zv = _z(_vol_tempo(), W)
    return part.select(
        (share * common * agree_max * zv.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="five_one_consensus_xwin_persist_dur_w_agree_max_abs_x_voltempo_abs",
    mechanism=(
        "Double composite on the champion weighting with the tempo lens: "
        "the R15B-admitted five_one_consensus_xwin_persist_dur_w_agree_"
        "max_abs (t 32.61 -- agree_max_abs belief weighting won by "
        "patricide on this carrier) further multiplied by "
        "|z_300(buy_vol_60s + sell_vol_60s)|, the NEW executed-volume "
        "tempo lens making its debut. Form (c) agree_max weighting x "
        "lens from the R16B brief: cross-scale invariance answers how "
        "DURABLE the commitment is, agree_max answers how HARD the "
        "agreeing bloc is committed, and the tempo magnitude answers "
        "under HOW MUCH consumption the structure persists -- three "
        "orthogonal commitment axes (time-scale, conviction structure, "
        "trade volume) composed on the champion carrier. R2 killed "
        "standalone vol-tempo z; R15B proved standalone-dead granularity "
        "columns revive as lens conditioners on live carriers. Predicted "
        "POSITIVE RankIC at 15-300s; triple-product sparsity under the "
        "|mean IC| >= 0.03 floor and dedup vs the agree_max parent are "
        "the primary death channels. Warm-up null, exact zero outside "
        "persist rows."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, buy_vol_60s, sell_vol_60s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16B brief direction 2(c): agree_max_abs-weighted "
        "xwin-persist champion x NEW trade-behavior lens (executed-"
        "volume tempo magnitude, lens debut)."
    ),
    compute=compute,
)
