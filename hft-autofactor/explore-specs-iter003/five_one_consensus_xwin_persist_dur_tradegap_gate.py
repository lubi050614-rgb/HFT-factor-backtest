"""Explore-lane prototype spec (iter-003 R16, family R16B).

five_one_consensus_xwin_persist_dur_tradegap_gate: the admitted cross-window
persistence five_one carrier gated by the CURRENT trade-silence regime --
emitted only while z_300(trade_gap_ms) >= 1.0 (prints drying up vs own norm).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for slow z AND persist share
W_F = 20   # 20 x 3s rows = 60s trailing window for the fast z-view
LAG = 5    # 5 x 3s rows = 15s velocity lookback
GATE = 1.0  # one-sided z_300(trade_gap_ms) regime threshold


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
    """common direction x persist share x 1[trade-gap z >= 1.0 right now]."""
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
    zg = _z(pl.col("trade_gap_ms"), W)
    silent_now = (zg >= GATE).cast(pl.Float64)
    return part.select((share * common * silent_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_consensus_xwin_persist_dur_tradegap_gate",
    mechanism=(
        "Durable commitment read through a silent tape: the admitted "
        "five_one_consensus_xwin_persist_dur emitted ONLY while "
        "z_300(trade_gap_ms) >= 1.0 right now -- the time since the last "
        "print is stretched at least 1sigma beyond its own trailing-300s "
        "norm; rows outside the trade-silence regime are exactly zero. "
        "Form (b) lens-as-gate from the R16B brief, using a NEW "
        "trade-behavior column: a cross-scale-invariant supermajority "
        "that persists while the tape goes QUIET is commitment expressed "
        "in resting quotes but not yet consumed by prints -- the "
        "unexecuted-interest state where the consensus still has its "
        "full information edge; when prints flow freely the same "
        "consensus is being arbitraged away in real time. The 1.0sigma "
        "one-sided threshold is deliberately softer than the 1.5sigma "
        "extremity gates: the persist carrier is already sparse, so a "
        "harder gate would push the joint state under the |mean IC| >= "
        "0.03 floor. Predicted POSITIVE RankIC at 15-300s; gate sparsity "
        "under the floor is the primary death channel. Warm-up null, "
        "exact zero outside silence-regime rows."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, trade_gap_ms, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16B brief direction 2(b): lens as GATE -- a NEW "
        "trade-behavior column (trade_gap_ms trade-silence regime) "
        "gating the proven xwin-persist carrier."
    ),
    compute=compute,
)
