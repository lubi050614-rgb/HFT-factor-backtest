"""Explore-lane prototype spec (iter-003 R16, family R16B).

touchconc_zext_persist_dur_w_ltshare_abs: the admitted touch-concentration
z-extremity persistence duration weighted by |z_300(large_trade_share_60s)|
-- sustained executable-queue one-sidedness under a large-trade participation
regime stretch. NEW carrier x NEW lens pair.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND persistence share
GATE = 1.5  # |z_300(touch-conc asymmetry)| extremity threshold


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
    """sign(touch z) x extremity-persist share x |z_300(large-trade share)|."""
    zc = _z(_touch_conc_asym(), W)
    ext = (zc.abs() >= GATE).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    zl = _z(pl.col("large_trade_share_60s"), W)
    return part.select((share * zc.sign() * zl.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_persist_dur_w_ltshare_abs",
    mechanism=(
        "Sustained executable-queue one-sidedness under a large-trade "
        "participation stretch: the admitted touchconc_zext_persist_dur "
        "(trailing-300s share of rows with |z_300(touch-conc asymmetry)| "
        ">= 1.5, signed by the current z-direction) weighted by "
        "|z_300(large_trade_share_60s)| -- a NEW carrier x NEW lens pair "
        "no prior round touched. The carrier measures structural "
        "one-sidedness AT the executable price (the queue everyone can "
        "trade against, surviving hundreds of refreshes); the weight "
        "marks how much of current volume is block-size prints, "
        "stretched-vs-compressed against its own norm, direction-free. A "
        "touch that has stayed extreme for minutes WHILE large-trade "
        "participation is simultaneously stretched is the book footprint "
        "being fed by institutional-size interest, not retail churn -- "
        "the continuation qualifier the pure book carrier cannot see. "
        "This ports the R15B fifth-layer trade-behavior mine onto a "
        "second proven carrier family. Predicted POSITIVE RankIC at "
        "15-900s; dedup vs the carrier parent is the primary death "
        "channel. Warm-up null, exact zero outside extremity-persist "
        "rows."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, large_trade_share_60s",
    inspiration=(
        "iter-003 R16B brief direction 2(a)/4: belief weighting by a NEW "
        "trade-behavior lens on a proven carrier, NEW carrier x NEW lens "
        "combination (touchconc zext persist x large-trade-share)."
    ),
    compute=compute,
)
