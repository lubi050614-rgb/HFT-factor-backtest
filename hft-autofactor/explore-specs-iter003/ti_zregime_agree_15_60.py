"""Explore-lane prototype spec (iter-003 R8, family R8A).

ti_zregime_agree_15_60: cross-window REGIME agreement between the fast and
slow taker-imbalance columns. z_120(trade_imbalance_15s) amplified by
|z_300(trade_imbalance_60s)|, ONLY when both regime z-scores share sign;
zero on disagreement. Multi-timescale taker-regime consensus.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W_FAST = 40   # 40 x 3s rows = 120s trailing z window for the 15s column
W_SLOW = 100  # 100 x 3s rows = 300s trailing z window for the 60s column


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """zf * |zs| when signs agree; 0 on disagreement; warm-up null.

    zf = z_120(trade_imbalance_15s) -- fast taker surprise;
    zs = z_300(trade_imbalance_60s) -- slow taker surprise.
    """
    zf = _z(pl.col("trade_imbalance_15s"), W_FAST)
    zs = _z(pl.col("trade_imbalance_60s"), W_SLOW)
    agree = (zf.sign() == zs.sign()).cast(pl.Float64)
    return part.select((zf * zs.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ti_zregime_agree_15_60",
    mechanism=(
        "Cross-window taker-regime consensus: z_120(trade_imbalance_15s) "
        "amplified by |z_300(trade_imbalance_60s)|, emitted ONLY when "
        "both regime z-scores share sign. Each column is scored against "
        "ITS OWN trailing distribution -- the 15s taker balance versus "
        "its 120s norm (fresh aggression surprise), the 60s taker "
        "balance versus its 300s norm (sustained aggression surprise). "
        "Same-sign agreement means taker flow is unusually one-sided at "
        "BOTH the quarter-minute and the full-minute regime scale "
        "simultaneously: the freshest marketable prints AND the minute "
        "context are both stretched in the same direction -- the "
        "highest-conviction informed-aggression state, whose direction "
        "continues while the resting book drains. Disagreement (fast "
        "surprise fighting the slow regime) is exactly zero: fast "
        "prints against the minute trend are mean-reverting noise, not "
        "new information. Economically distinct from library "
        "ti_concord_15_60 (min-form persistence on the RAW bounded "
        "windows -- no regime normalization, so it cannot separate a "
        "quiet tape tilting slightly buyish from a loud tape extremely "
        "buyish) and from ti_accel_15_60 (raw fast-minus-slow gap, a "
        "mismatch object): this is a regime-surprise AGREEMENT object "
        "built from the two engine columns' own trailing norms."
    ),
    info_set="trade_imbalance_15s, trade_imbalance_60s (batch-2 + library)",
    inspiration=(
        "iter-003 R8A family brief direction 5: multi-window agreement "
        "forms on trade imbalance -- regime-z consensus across the two "
        "engine taker windows (raw-window agreement is the library "
        "ti_concord_15_60; the regime-normalized form is untested)."
    ),
    compute=compute,
)
