"""Explore-lane prototype spec (iter-003 R8, family R8D).

touch_conc_asym_1p5sig_revert_15s: hard 1.5sigma-gated REVERT of the
touch-concentration asymmetry -- minus the 15s z-velocity, emitted only
when the concentration regime itself is stretched beyond 1.5sigma
(decay of an extreme head-piling regime).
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
    """-dz * |z| * (|z|>=1.5); two-sided gate; warm-up null.

    Sub-threshold rows are exactly zero; within the gated regime the
    reversion bet scales with |z|.
    """
    z = _z(_touch_conc_asym(), W)
    dz = z - z.shift(LAG)
    gate = (z.abs() >= 1.5).cast(pl.Float64)
    return part.select((-dz * z.abs() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_asym_1p5sig_revert_15s",
    mechanism=(
        "Decay of a stretched touch-concentration regime: minus the 15s "
        "z-velocity of the touch-concentration asymmetry, weighted by "
        "|z|, emitted ONLY when the concentration regime is stretched "
        "beyond 1.5sigma (two-sided hard gate); sub-threshold rows are "
        "exactly zero. The economic bet is spoof-vs-real: a touch "
        "stacked unusually one-sided at the executable level is often "
        "transient display -- size posted to look urgent (spoof / "
        "quote-fade positioning) rather than to execute, and such "
        "extreme head-concentration decays as the displayed size is "
        "pulled. Betting AGAINST the velocity of a stretched "
        "concentration regime is therefore a bet that the extreme "
        "placement is unwinding -- the spoof being lifted -- and the "
        "price pressure it projected reverses within seconds. Real, "
        "execution-bound piling shows up as persistent moderate "
        "concentration, not 1.5sigma extremes, so the gate isolates "
        "the unstable display regime. Round-6 established 1.5sigma "
        "two-sided gates as live and 3sigma as too tight; this applies "
        "that gate to a shape-reversion question rather than an "
        "imbalance-acceleration one."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R8-D family brief direction 1 (touch concentration "
        "dynamics + spoofing-vs-real replenishment); round-6 threshold "
        "sweep (1.5sigma live, 3sigma dead); spoofing/layering "
        "literature (displayed size that is pulled rather than "
        "executed)."
    ),
    compute=compute,
)
