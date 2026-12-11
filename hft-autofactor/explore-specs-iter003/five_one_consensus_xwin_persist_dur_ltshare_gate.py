"""Explore-lane prototype spec (iter-003 R18, family R18C).

five_one_consensus_xwin_persist_dur_ltshare_gate: the KING cross-window
persistence carrier gated by the CURRENT large-trade participation regime --
emitted only while |z_300(large_trade_share_60s)| >= 1.0. Lens-as-gate on
the never-gated king carrier, unsigned participation lens.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for slow z AND persist share
W_F = 20    # 20 x 3s rows = 60s trailing window for the fast z-view
LAG = 5     # 5 x 3s rows = 15s velocity lookback
LGATE = 1.0  # two-sided |z_300(large_trade_share_60s)| regime threshold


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
    """common direction x persist share x 1[|ltshare z| >= 1.0 right now]."""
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
    zl = _z(pl.col("large_trade_share_60s"), W)
    bigpart_now = (zl.abs() >= LGATE).cast(pl.Float64)
    return part.select((share * common * bigpart_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_consensus_xwin_persist_dur_ltshare_gate",
    mechanism=(
        "Supermajority persisting through the institutional-PRESENCE "
        "regime: the KING carrier five_one_consensus_xwin_persist_dur "
        "(+0.1383, t 31.4 -- trailing-300s share of rows where the exact "
        "one-of-five dissent configuration with a four-layer consensus "
        "(slow 300s z-view) coincides with a >=4-of-5 supermajority under "
        "the fast 60s z-view pointing the SAME way, signed by the common "
        "direction) emitted ONLY while |z_300(large_trade_share_60s)| >= "
        "1.0 right now -- the fraction of volume consumed by large prints "
        "stretched OR compressed at least 1sigma vs its own trailing "
        "norm; rows outside the participation regime are exactly zero. "
        "Lens-as-GATE ported to the never-gated king carrier with the "
        "UNSIGNED participation lens: unlike the ltns gate (block-flow "
        "net lean), this gate isolates the regime where large prints "
        "DOMINATE-or-abandon volume regardless of directional lean. The "
        "two-sided magnitude keeps the gate direction-free (direction "
        "belongs to the carrier sign): cross-scale-invariant persistence "
        "while participation is stretched is consensus being constructed "
        "inside the big-order arena; persistence under unusually "
        "compressed participation is consensus holding with the arena "
        "empty -- both departures from the routine-participation baseline "
        "the ungated carrier averages over. Gate: train 55d / OOS 10d + "
        "1d embargo, purged day-blocked walk-forward. RankIC-primary: per "
        "horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 same sign, "
        "|IS mean IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85. Predicted POSITIVE RankIC "
        "at 15-900s; if the gate sparsifies the king below the |mean IC| "
        ">= 0.03 floor that is a clean informative death. Dedup vs the "
        "ltns-gate sibling and the weighted siblings are the other death "
        "channels. Warm-up null, exact zero outside participation-regime "
        "rows."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, large_trade_share_60s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R18C brief direction 4-5: lens-gate form expansion -- "
        "ltshare regime gate on the never-gated king carrier "
        "(five_one_consensus_xwin_persist_dur)."
    ),
    compute=compute,
)
