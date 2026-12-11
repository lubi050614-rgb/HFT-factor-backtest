"""Explore-lane prototype spec (iter-003 R18, family R18C).

wdi_zext_fade_dur_60s_tradegap_gate: the watchlist depth-weighted fade
duration carrier (R17 ltshare-replaced) gated by the CURRENT trade-timing
regime -- emitted only while |z_300(trade_gap_ms)| >= 1.0. Depth unwinding
during tape silence: resting-interest resolution not yet in prints.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
W2 = 20      # 20 x 3s rows = 60s trailing peak AND share window (wdi sweet spot)
GATE = 1.5   # |z_300| extremity the recent peak must have reached
DROP = 1.0   # |z_300| decay below that peak marking the fade state
GGATE = 1.0  # two-sided |z_300(trade_gap_ms)| regime threshold


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(-sign(z)) x 60s wdi fade share x 1[|trade-gap z| >= 1.0 now]."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zg = _z(pl.col("trade_gap_ms"), W)
    timing_now = (zg.abs() >= GGATE).cast(pl.Float64)
    return part.select((share * (-zw.sign()) * timing_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_dur_60s_tradegap_gate",
    mechanism=(
        "Depth unwinding during tape silence: the watchlist lineage "
        "carrier wdi_zext_fade_dur_60s (R16 -- trailing-60s share of "
        "rows in the wdi fade state, a >=1.5sigma peak of |z_300(wdi)| "
        "decayed by >=1.0sigma, signed OPPOSITE the current z-direction; "
        "R17 ltshare-REPLACED as w_ltshare_abs) emitted ONLY while "
        "|z_300(trade_gap_ms)| >= 1.0 right now -- the time since the "
        "last print stretched OR compressed at least 1sigma vs its own "
        "trailing norm; rows inside routine timing are exactly zero. "
        "Lens-as-GATE on the fade carrier with the trade-timing lens: "
        "the brief's mechanism is depth-reserve resolution NOT yet in "
        "prints -- a visible wall thinning while the tape is SILENT is "
        "resting interest being repositioned before any execution "
        "reveals it, the most information-bearing fade rows; the "
        "two-sided gate also admits print-burst rows where the unwind is "
        "being consumed as fast as it appears. The replaced ltshare-"
        "weight sibling scales the carrier everywhere; the gate's exact "
        "zero-mass outside timing-regime rows is the structural "
        "differentiator. Direction belongs to the carrier's opposite-"
        "sign convention; the two-sided magnitude keeps the gate "
        "direction-free. Gate: train 55d / OOS 10d + 1d embargo, purged "
        "day-blocked walk-forward. RankIC-primary: per horizon IS+OOS "
        "Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean "
        "IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85. Predicted NEGATIVE RankIC at "
        "15-60s under the opposite-sign convention; gate sparsity under "
        "the floor and dedup vs the w_ltshare_abs replacement and the "
        "magnitude-fade parent are the death channels. Warm-up null, "
        "exact zero outside timing-regime rows."
    ),
    info_set="wdi, trade_gap_ms",
    inspiration=(
        "iter-003 R18C brief direction 14: lens-gate form expansion -- "
        "trade-timing gate on the watchlist wdi fade carrier, depth "
        "unwinding during tape silence."
    ),
    compute=compute,
)
