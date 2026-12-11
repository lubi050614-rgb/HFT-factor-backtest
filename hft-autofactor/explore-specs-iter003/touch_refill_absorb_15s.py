"""Explore-lane prototype spec (iter-003 R8, family R8D).

touch_refill_absorb_15s: one-sided touch REBUILD under fire -- the 15s
z-velocity of the bid touch queue while sells aggress (minus the ask
mirror): committed defenders actively refilling the level being hit.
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


def compute(part: pl.DataFrame) -> pl.Series:
    """dz(bid1) x (-ti15) - dz(ask1) x ti15; warm-up null."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    zb = _z(bq, W)
    za = _z(aq, W)
    dzb = zb - zb.shift(LAG)
    dza = za - za.shift(LAG)
    ti = pl.col("trade_imbalance_15s")
    return part.select((dzb * (-ti) - dza * ti).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_refill_absorb_15s",
    mechanism=(
        "Refilling under fire -- the queue-holding signal in real "
        "time: the 15s z-velocity of the BID touch queue when the "
        "15s trade imbalance is net-SELL (minus the ask-side mirror). "
        "A fat queue alone is static; a queue that GROWS exactly "
        "while aggression is consuming it is a committed defender "
        "actively replenishing the executable level -- the strongest "
        "form of touch absorption, because the defender reveals "
        "willingness by rebuilding into the flow rather than by "
        "resting passively. Bid refills during sell aggression predict "
        "the downside being held (floor, upward resolution); ask "
        "refills during buy aggression predict the ceiling (downward "
        "resolution); the signed combination carries the defended "
        "direction. When the queue is shrinking with the flow instead, "
        "the defender is capitulating and the aggression continues. "
        "The fast 15s trade column matches the 15s rebuild clock. "
        "Distinct from the static-wall sibling (level z x flow) and "
        "from the hidden-layer absorption factors: this is displayed "
        "touch size, actively rebuilt, on the fast clock."
    ),
    info_set="bid1_qty, ask1_qty, trade_imbalance_15s",
    inspiration=(
        "iter-003 R8-D family brief direction 4 (touch-size absorption "
        "-- a fat touch absorbing aggressive flow); queue-holding/"
        "replenishment-under-fire as commitment signaling; fast 15s "
        "columns work when they carry book information."
    ),
    compute=compute,
)
