"""Explore-lane prototype spec (iter-003 R8, family R8D).

touch_wall_x_ti_60s: interaction -- 60s aggressive flow (trade
imbalance) meeting an unusually thick COMBINED touch wall
(z of bid1_qty + ask1_qty): flow-into-a-cushion reversion.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(-trade_imbalance_60s) x z(bid1_qty + ask1_qty); warm-up null."""
    wall = pl.col("bid1_qty").cast(pl.Float64) + pl.col("ask1_qty").cast(pl.Float64)
    z_wall = _z(wall, W)
    ti = pl.col("trade_imbalance_60s")
    return part.select(((-ti) * z_wall).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_wall_x_ti_60s",
    mechanism=(
        "Aggressive flow running into a wall: the signed-against-flow "
        "product of the 60s trade imbalance and the trailing-300s z of "
        "the COMBINED touch queue size (bid1_qty + ask1_qty). When "
        "aggressive flow (buys or sells) arrives while BOTH touch "
        "queues are unusually fat, the executable book is a cushion, "
        "not a membrane: the aggression is absorbed by thick resting "
        "size at the very levels it must trade through, price impact "
        "is blunted, and the flow-driven move is far more likely to "
        "stall and revert than to continue -- hence the sign is "
        "against the flow. When the touch is thin, the same flow "
        "consumes the queue and walks the price (continuation), and "
        "the factor is near zero because the wall z is not stretched. "
        "This is the queue-holding hypothesis measured at the touch "
        "itself: the admitted absorption factors use the HIDDEN "
        "beyond-L5 share as the absorbing layer; here the absorbing "
        "layer is the displayed executable queue, a different economic "
        "location, and the interaction form keeps it in the live class "
        "rather than a dead size-level z."
    ),
    info_set="bid1_qty, ask1_qty, trade_imbalance_60s",
    inspiration=(
        "iter-003 R8-D family brief direction 4 (touch-size absorption "
        "of aggressive flow); absorption/iceberg literature; "
        "interactions survived where bare levels died."
    ),
    compute=compute,
)
