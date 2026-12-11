"""Explore-lane prototype spec (iter-003 R8, family R8D).

touch_conc_asym_zvel_15s: fast 15s z-velocity of the touch-concentration
asymmetry (bid1_qty/depth_bid5 - ask1_qty/depth_ask5) -- which side is
actively piling queue size at the executable price level itself.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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
    """15s z-velocity of the touch-concentration asymmetry; warm-up null."""
    z = _z(_touch_conc_asym(), W)
    return part.select((z - z.shift(LAG)).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_asym_zvel_15s",
    mechanism=(
        "Queue-piling at the executable price, side against side: "
        "bid1_qty/depth_bid5 is the fraction of the bid side's visible "
        "top-5 depth parked exactly AT the touch (queue concentration at "
        "the head); the bid-minus-ask difference of these shares says "
        "which side is stacking the tradeable level, and its 15s "
        "z-velocity catches the ACTIVE migration event. Queue-position "
        "theory: size arriving at the touch is the costliest, most "
        "competitive placement (queue-jumping ahead of expected action), "
        "so a fast bid-side concentration pulse flags traders who expect "
        "the bid touch to be consumed or defended imminently -- urgent "
        "executable interest that resolves within seconds and precedes "
        "the impact it signals. This is the touch-vs-level-2 boundary, "
        "a layer no library factor measures: the admitted concentration "
        "factors (conc_imb_z/mom, visible_share, hidden shares) all use "
        "the top5-vs-full-book boundary, and the static-shape level of "
        "any share is in the dead class -- this is its fast derivative."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R8-D family brief direction 1 (touch concentration "
        "dynamics on the touch/top-5 boundary); queue-position and "
        "queue-jump signaling; round-1 lesson that fast book-state "
        "deltas carry 15-30s horizons."
    ),
    compute=compute,
)
