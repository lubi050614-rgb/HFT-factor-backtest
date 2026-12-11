"""Explore-lane prototype spec (iter-003 R17, family R17D).

wdi_fbi_zvel_agree_meanrun_w_agree_max_abs_x_ltns_abs: the R16 patricide
agree_max-weighted wdi x fbi meanrun carrier further multiplied by
|z_300(large_trade_net_share_60s)| -- belief x trade-lens double weighting
on the depth-vs-reserve velocity-agreement carrier.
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
    """sign(wdi vel) x max(|z|) x mean episode len x |z(block-flow)|."""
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
    agree_max = pl.max_horizontal(zw.abs(), zb.abs())
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select(
        (mean_run * vw.sign() * agree_max * zl.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_w_agree_max_abs_x_ltns_abs",
    mechanism=(
        "Belief x trade-lens double weighting on the depth-vs-reserve "
        "velocity-agreement carrier: the R16-admitted wdi_fbi_zvel_"
        "agree_meanrun_w_agree_max_abs (mean length of trailing-300s "
        "episodes where the 5-level depth-weighted z-velocity and the "
        "full-book z-velocity point the same way, signed by the wdi "
        "velocity, weighted by the MAX |z_300| of the two agreeing "
        "layers -- the agree_max patricide of the w_wdi_abs parent at "
        "rho 0.9160) further multiplied by |z_300(large_trade_net_"
        "share_60s)|, R16's champion trade lens (t +34.55 on the xwin-"
        "persist carrier). The wdi_fbi pair HAS dissent structure -- "
        "visible depth and whole-book reserve can migrate opposite ways "
        "-- which is why agree_max wins here per the R15 law; the block-"
        "flow magnitude adds the executed-trade axis: a long depth-vs-"
        "reserve coherence run whose dominant layer sits far out on its "
        "tail AND whose backdrop carries stretched signed institutional "
        "flow is commitment confirmed from the book AND the tape at "
        "once. Predicted positive RankIC at 15-900s in the wdi-velocity "
        "direction; warm-up null, never zero-filled; dedup |Spearman| "
        "against the agree_max parent (rho 0.9160 already separates it "
        "from the grand-parent, but the double weight must clear the "
        "pooled <= 0.85 gate on its own) and the |mean IC| >= 0.03 "
        "floor on the triple product are the primary death channels."
    ),
    info_set="wdi, total_bid_vol, total_ask_vol, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R17D brief direction 1: wdi_fbi_zvel_agree series x "
        "agree_max x ltns -- the untested agree_max x trade-lens double "
        "weighting ported to the R16 patricide meanrun carrier."
    ),
    compute=compute,
)
