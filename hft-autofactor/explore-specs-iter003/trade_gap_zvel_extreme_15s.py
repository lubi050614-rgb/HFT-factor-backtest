"""Explore-lane prototype spec (iter-003 R8, family R8A).

trade_gap_zvel_extreme_15s: extremity-weighted z-VELOCITY on the inter-trade
gap (trade_gap_ms, log-compressed). The 15s change rate of z_300(log1p gap)
weighted by |z|: fires when the tape is ALREADY unusually quiet (or unusually
busy) and the quiet/busy regime is itself moving fast -- liquidity-vacuum
build-up or resolution dynamics.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback for velocity


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """dz * |z| where dz = 15s z-velocity of log1p(trade_gap_ms); warm-up null."""
    z = _z(pl.col("trade_gap_ms").log1p(), W)
    dz = z - z.shift(LAG)
    return part.select((dz * z.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="trade_gap_zvel_extreme_15s",
    mechanism=(
        "Liquidity-vacuum dynamics: the 15s z-velocity of z_300(log1p "
        "trade_gap_ms), weighted by the extremity |z| of the quiet-tape "
        "regime. trade_gap_ms measures milliseconds since the most recent "
        "trade -- the only direct tape-silence gauge on the panel. A HIGH "
        "z means the tape is unusually quiet versus its own 300s norm: "
        "resting liquidity is not being consumed, either because "
        "participants are waiting for information (quiet-before-the-move) "
        "or because quotes have been pulled (vacuum). When that extreme "
        "quiet is STILL DEEPENING fast (dz > 0 at high |z|), the vacuum "
        "is actively building: the next arriving order meets a thinner "
        "book and its price impact amplifies, so the resolution of the "
        "silence tends to be a directional jump. When dz < 0 at high |z|, "
        "the silence is actively BREAKING: executions resume into a "
        "depleted queue and the first prints carry disproportionate "
        "information. The |z| weight suppresses routine inter-trade "
        "noise, so only extreme-regime transitions score. Economically "
        "distinct from gap_x_direction (round-1, z(gap) x sign(TI), died "
        "on retention): that asked WHICH DIRECTION the quiet resolves "
        "using concurrent aggression; this asks whether the quiet regime "
        "is ITSELF moving fast at extreme levels -- a pure vacuum-"
        "dynamics signal, unsigned, letting the screen discover whether "
        "building or breaking vacuums predict. Also distinct from the "
        "lastgap_* family (last-minus-mid price gap, a price-side "
        "aggression object): trade_gap_ms is a TIME-domain liquidity-"
        "vacuum object with zero construction overlap. Round-5 "
        "established that gap/large-trade state carries the z-vs-"
        "velocity signal family; trade_gap_ms is the untested purest "
        "gap-state base."
    ),
    info_set="trade_gap_ms (wishlist batch-1)",
    inspiration=(
        "iter-003 R8A family brief direction 3: trade_gap_ms dynamics "
        "(liquidity-vacuum / quiet-before-move). Only one trade_gap_ms "
        "spec ever ran (gap_x_direction, round-1 retention fail); the "
        "extremity-weighted z-velocity template, validated on gap/large-"
        "trade state in round-5, is applied to the raw tape-silence "
        "base."
    ),
    compute=compute,
)
