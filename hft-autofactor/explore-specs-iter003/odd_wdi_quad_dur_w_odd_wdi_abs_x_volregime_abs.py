"""Explore-lane prototype spec (iter-003 R18, family R18D).

odd_wdi_quad_dur_w_odd_wdi_abs_x_volregime_abs: the self-belief-weighted
deep odd-man dissent carrier crossed with the king axis -- minority
conviction x volatility-regime double weighting.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND odd-man share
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
    """sign(odd wdi) x |z_300(wdi)| x odd share x |rv z|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    zv = _z(pl.col("rv_300s"), W)
    return part.select((share * sw * zw.abs() * zv.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_w_odd_wdi_abs_x_volregime_abs",
    mechanism=(
        "Self-belief weighting x king axis on the deep odd-man base: "
        "the admitted odd_wdi_quad_dur_w_odd_wdi_abs (resting oir, "
        "live ofi_15s and touch-conc z-velocity agree while deep wdi "
        "ALONE dissents, signed by the odd depth layer, weighted by "
        "|z_300(wdi)| -- the MINORITY conviction dimension, R14 "
        "admission) multiplied by |z_300(rv_300s)|. The R17 ledger "
        "showed the UNweighted volregime cross on this base died "
        "pooled dedup at rho ~0.92 against BOTH the odd_wdi self-"
        "belief parent and the ltshare sibling -- so the brief pairs "
        "the king axis with the self-belief weight instead: the "
        "composition asks whether the volregime increment survives "
        "when the carrier already carries the dissenter's OWN "
        "magnitude. An extreme deep imbalance facing down three "
        "agreeing surface views while realized variance sits far from "
        "its norm is iceberg-scale informed placement MAINTAINED "
        "through turbulence -- the committed lone dissenter holding "
        "its conviction exactly when the risk backdrop is stretched, "
        "the odd-cell regularity under the king axis. Split: train "
        "55d / OOS 10d + 1d embargo, purged day-blocked walk-forward. "
        "Criteria: RankIC-primary: per horizon IS+OOS Newey-West |t|"
        ">=2.0, retention>=0.5 same sign, |IS mean IC|>=0.03 and "
        "|OOS mean IC|>=0.03; panel |Spearman|<=0.85; pooled dedup "
        "|Spearman|<=0.85. Predicted POSITIVE RankIC signed by the "
        "odd wdi at 15-900s; dedup vs the self-belief parent (rho "
        "0.92 wall) and the agree_max-volregime sibling are the death "
        "channels. Warm-up null."
    ),
    info_set="oir, ofi_15s, wdi, rv_300s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R18D brief direction 14: self-belief-weighted "
        "carrier + king axis -- odd_wdi_quad_dur_w_odd_wdi_abs x "
        "|z_300(rv_300s)|, the minority-conviction composition."
    ),
    compute=compute,
)
