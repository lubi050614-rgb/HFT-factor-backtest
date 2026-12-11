"""Explore-lane prototype spec (iter-003 round 18, family R18A).

wdi_fbi_zvel_agree_meanrun_x_volregime_abs_w_ltns_abs: compose the TWO live
increments on the wdi x fbi meanrun carrier -- the admitted volregime cross
(single condition 4h, +0.1344) additionally weighted by
|z_300(large_trade_net_share_60s)|, the block-flow magnitude; the weighting
analogue of the admitted ltns_gate sibling.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mean run
LAG = 5  # 5 x 3s rows = 15s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid - total_ask)/(total_bid + total_ask); null on empty book."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(wdi vel) x mean run x |rv z| x |ltns z|."""
    zw = _z(pl.col("wdi"), W)
    zb = _z(_fullbook_imb(), W)
    vw = zw - zw.shift(LAG)   # 5-level depth-weighted z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vw.sign() == vb.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    zv = _z(pl.col("rv_300s"), W)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select(
        (mean_run * vw.sign() * zv.abs() * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_x_volregime_abs_w_ltns_abs",
    mechanism=(
        "Compose the two live increments on the wdi x fbi meanrun "
        "carrier: the admitted wdi_fbi_zvel_agree_meanrun_x_volregime_"
        "abs (mean length of trailing-300s episodes where the 5-level "
        "depth-weighted z-velocity and the full-book z-velocity point "
        "the same way, signed by the wdi velocity, weighted by "
        "|z_300(rv_300s)| -- single condition 4 horizons, +0.1344) "
        "additionally weighted by |z_300(large_trade_net_share_60s)|. "
        "The ltns dimension already lives on this carrier as a GATE "
        "(the R17A ltns_gate admission, t +25.89); this is the "
        "weighting analogue composed WITH the volregime cross instead "
        "of replacing it. The three coordinates are construction-"
        "distant: episode length (book coherence), volatility-regime "
        "stretch (pure magnitude), and block-flow lean magnitude "
        "(institutional intensity, direction-free here). A depth-vs-"
        "reserve coherence run holding through a non-routine vol "
        "state WHILE block-size prints lean hard is the two book "
        "halves moving together under turbulence exactly when big "
        "orders are active. Gate (runner-baked): split = \"train 55d "
        "/ OOS 10d + 1d embargo, purged day-blocked walk-forward\"; "
        "criteria = \"RankIC-primary: per horizon IS+OOS Newey-West "
        "|t|>=2.0, retention>=0.5 same sign, |IS mean IC|>=0.03 and "
        "|OOS mean IC|>=0.03; panel |Spearman|<=0.85; pooled dedup "
        "|Spearman|<=0.85.\" Predicted POSITIVE RankIC at 15-900s; "
        "triple-product sparsity under the IC floor and dedup rho "
        "against the volregime parent, the ltns_gate and the agree_"
        "max/w_wdi siblings are the death channels. Warm-up null, "
        "never zero-filled."
    ),
    info_set=(
        "wdi, total_bid_vol, total_ask_vol, rv_300s, "
        "large_trade_net_share_60s"
    ),
    inspiration=(
        "iter-003 R18A brief direction 7: volregime cross + block-"
        "flow weight composition on the wdi_fbi meanrun carrier -- "
        "the weighting analogue of the admitted ltns_gate sibling."
    ),
    compute=compute,
)
