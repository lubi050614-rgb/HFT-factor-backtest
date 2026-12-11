"""Explore-lane prototype spec (iter-003 R8, family R8D).

touch_deep_veldiff_15s: cross-layer velocity divergence -- the 15s
z-velocity of the touch-concentration asymmetry MINUS the 15s
z-velocity of the deep-leverage asymmetry (head migration outrunning
the reserves, or reserves moving before the head).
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
    """zvel(touch-conc asym) - zvel(deep-lev asym); warm-up null."""
    zt = _z(_touch_conc_asym(), W)
    zl = _z(_deep_lev_asym(), W)
    return part.select(
        ((zt - zt.shift(LAG)) - (zl - zl.shift(LAG))).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="touch_deep_veldiff_15s",
    mechanism=(
        "Cross-layer lead/lag of liquidity migration: the 15s z-velocity "
        "of the touch-concentration asymmetry minus the 15s z-velocity "
        "of the deep-leverage asymmetry. The two layers of the same "
        "side's book can move at different speeds, and the GAP between "
        "their normalized velocities is the migration front. POSITIVE "
        "gap: the head is piling one-sided while the reserves behind "
        "it are NOT lengthening at the same pace -- executable urgency "
        "outrunning its backing, a thin-backed front that either "
        "consumes the opposite touch within seconds (if real) or is "
        "display-only and snaps back (if spoofed). NEGATIVE gap: the "
        "reserves are moving one-sided BEFORE the head does -- support "
        "stacking deep ahead of surfacing, the signature of patient "
        "programs about to work the touch. Each layer's own velocity "
        "is already regime-normalized, so the difference is a pure "
        "relative-speed question no single-layer factor can ask, and "
        "it is a derivative (not a level), in the live class."
    ),
    info_set=(
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5, total_bid_vol, "
        "total_ask_vol"
    ),
    inspiration=(
        "iter-003 R8-D family brief directions 2-3 (deep leverage "
        "diverging from touch concentration; cross-level lead/lag); "
        "migration-front hypothesis -- which book layer leads the "
        "repositioning."
    ),
    compute=compute,
)
