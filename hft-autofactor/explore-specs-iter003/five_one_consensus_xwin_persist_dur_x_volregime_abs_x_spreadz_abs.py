"""Explore-lane prototype spec (iter-003 round 18, family R18A).

five_one_consensus_xwin_persist_dur_x_volregime_abs_x_spreadz_abs: DOUBLE
condition on the KING carrier -- the R17 project-wide champion (volregime-
weighted cross-window persistent five-layer supermajority, +0.1412@15s,
t +36.25) additionally crossed with |z_300(quoted_spread_ticks)|.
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
    """common direction x persist share x |rv z| x |spread z|."""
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
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (share * common * zv.abs() * zsp.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="five_one_consensus_xwin_persist_dur_x_volregime_abs_x_spreadz_abs",
    mechanism=(
        "Double condition on the project-wide king carrier: the R17 "
        "champion five_one_consensus_xwin_persist_dur_x_volregime_abs "
        "(+0.1412@15s, t +36.25 -- trailing-300s share of rows where "
        "the exact one-of-five dissent configuration [slow 300s z-"
        "view] and a >=4-of-5 supermajority [fast 60s z-view] point "
        "the SAME direction, signed by the common direction and "
        "weighted by |z_300(rv_300s)|, the patricide that crowned "
        "volregime over ltns at rho 0.9920) additionally multiplied "
        "by |z_300(quoted_spread_ticks)|. Composes the king axis with "
        "the ONLY interaction dimension that keeps strengthening OOS: "
        "both are state-rarity magnitudes orthogonal to the book/flow/"
        "iopv consensus construction and to each other. A cross-scale-"
        "invariant supermajority persisting while BOTH the volatility "
        "regime and the quoting-cost backdrop are non-routine is "
        "commitment maintained at double cost -- the continuation "
        "concentrates in the jointly-rare rows; either axis near-"
        "neutral down-weights the row. Gate (runner-baked): split = "
        "\"train 55d / OOS 10d + 1d embargo, purged day-blocked walk-"
        "forward\"; criteria = \"RankIC-primary: per horizon IS+OOS "
        "Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean "
        "IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85.\" Predicted POSITIVE RankIC "
        "at 15-900s; double-product sparsity under the IC floor and "
        "dedup rho against the king parent (rho 0.99+ risk is the "
        "primary death channel) and the spread-z/ltns-weighted king-"
        "carrier siblings. Warm-up null, exact zero outside persist "
        "rows."
    ),
    info_set=(
        "oir, ofi_15s, iopv_velocity, wdi, rv_300s, quoted_spread_ticks, "
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R18A brief direction 11: double condition on the "
        "king carrier -- volregime cross composed with the spread-z "
        "axis on the project-wide champion."
    ),
    compute=compute,
)
