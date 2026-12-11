"""Explore-lane prototype spec (iter-003 R8, family R8D).

touch_conc_vel_x_deeplev_z: interaction -- fast 15s z-velocity of the
touch-concentration asymmetry x slow deep-leverage regime z. Head-piling
is credible only when the reserves behind it lean the same way.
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
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def _deep_lev_asym() -> pl.Expr:
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    lb = pl.when((tb > 0.0) & (bq > 0.0)).then(tb.log() - bq.log()).otherwise(
        pl.lit(None, dtype=pl.Float64)
    )
    la = pl.when((ta > 0.0) & (aq > 0.0)).then(ta.log() - aq.log()).otherwise(
        pl.lit(None, dtype=pl.Float64)
    )
    return lb - la


def compute(part: pl.DataFrame) -> pl.Series:
    """zvel(touch-conc asym) x z(deep-lev asym); warm-up null."""
    zt = _z(_touch_conc_asym(), W)
    v_t = zt - zt.shift(LAG)
    zl = _z(_deep_lev_asym(), W)
    return part.select((v_t * zl).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_vel_x_deeplev_z",
    mechanism=(
        "Backed vs hollow head-piling (spoof-vs-real discriminator): "
        "the product of the fast 15s z-velocity of the "
        "touch-concentration asymmetry and the slow regime z of the "
        "deep-leverage asymmetry. When bids pile at the touch (fast "
        "velocity positive) AND the reserve span behind the bid touch "
        "is ALSO leaning bid (regime z positive), the head-piling is "
        "BACKED by replenishment capacity -- real commitment that "
        "sustains upward pressure; the product is large positive. When "
        "bids pile at the touch while the reserve span leans ask "
        "(regime z negative), the displayed urgency has no backing "
        "behind it -- the classic display-only posture that gets "
        "pulled, and the projected pressure reverses; the product is "
        "large negative. The slow regime factor acts as a credibility "
        "gate on the fast migration event: neither component alone "
        "conditions on the other, so the interaction is a genuinely "
        "new information dimension, and interactions are the class "
        "that survived where bare shape levels died."
    ),
    info_set=(
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5, total_bid_vol, "
        "total_ask_vol"
    ),
    inspiration=(
        "iter-003 R8-D family brief direction 2 (deep leverage x touch "
        "concentration divergence; spoofing-vs-real replenishment); "
        "interactions passed where levels died (rounds 2-3 lesson)."
    ),
    compute=compute,
)
